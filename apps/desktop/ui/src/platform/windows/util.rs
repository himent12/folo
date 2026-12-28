// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/{util.rs, display.rs}
//! Win32 helpers and `WindowsDisplay`: message word crackers, window longs, Windows version, system
//! appearance / DWM dark mode, cursors, process timing, `FOLO_UI_OFFSCREEN`, and connected monitors.

use crate::platform::services::{process_age, process_times};
use crate::*;
use ::windows::Wdk::System::SystemServices::RtlGetVersion;
use ::windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use ::windows::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
use ::windows::Win32::Graphics::Gdi::*;
use ::windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
use ::windows::Win32::System::SystemInformation::OSVERSIONINFOW;
use ::windows::Win32::UI::HiDpi::{
    GetDpiForMonitor, GetDpiForWindow, GetSystemMetricsForDpi, MDT_EFFECTIVE_DPI,
};
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::{BOOL, w};
use anyhow::{Result, anyhow};
use smallvec::SmallVec;
use std::{rc::Rc, sync::OnceLock};
use uuid::Uuid;

/// The low and high 16-bit words of a message parameter.
pub(crate) trait HiLoWord {
    fn hiword(&self) -> u16;
    fn loword(&self) -> u16;
    fn signed_hiword(&self) -> i16 {
        self.hiword() as i16
    }
    fn signed_loword(&self) -> i16 {
        self.loword() as i16
    }
}

macro_rules! impl_hilo {
    ($($t:ty),*) => {$(
        impl HiLoWord for $t {
            fn hiword(&self) -> u16 { ((self.0 >> 16) & 0xFFFF) as u16 }
            fn loword(&self) -> u16 { (self.0 & 0xFFFF) as u16 }
        }
    )*};
}
impl_hilo!(WPARAM, LPARAM);

crate::impl_fns! {
    pub(crate) fn get_window_long(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX) -> isize => unsafe {
        // SAFETY: reading a window long has no memory-safety preconditions; an invalid window gives 0.
        GetWindowLongPtrW(hwnd, index)
    };
    pub(crate) fn set_window_long(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX, value: isize) -> isize => unsafe {
        // SAFETY: callers own the meaning and lifetime of the stored window-long value.
        SetWindowLongPtrW(hwnd, index, value)
    };
    pub(crate) fn window_rect(hwnd: HWND) -> RECT => {
        let mut r = RECT::default();
        let _ = unsafe {
            // SAFETY: valid out pointer.
            GetWindowRect(hwnd, &mut r)
        };
        r
    };
    pub(crate) fn client_rect(hwnd: HWND) -> RECT => {
        let mut r = RECT::default();
        let _ = unsafe {
            // SAFETY: valid out pointer.
            GetClientRect(hwnd, &mut r)
        };
        r
    };
    pub(crate) fn set_pos_noactivate(hwnd: HWND, x: i32, y: i32, cx: i32, cy: i32, extra: SET_WINDOW_POS_FLAGS) -> bool => unsafe {
        // SAFETY: repositioning our own window without activating or changing z-order.
        SetWindowPos(hwnd, None, x, y, cx, cy, SWP_NOACTIVATE | SWP_NOZORDER | extra)
    }.is_ok();
    #[inline] pub(crate) fn logical_point(x: f32, y: f32, scale_factor: f32) -> Point<Pixels> => Point { x: px(x / scale_factor), y: px(y / scale_factor) };
    #[inline] pub(crate) fn lparam_logical(lparam: LPARAM, scale_factor: f32) -> Point<Pixels> => logical_point(lparam.signed_loword() as f32, lparam.signed_hiword() as f32, scale_factor);
    pub(crate) fn screen_to_client(hwnd: HWND, lparam: LPARAM) -> POINT => {
        let mut p = POINT { x: lparam.signed_loword() as i32, y: lparam.signed_hiword() as i32 };
        let _ = unsafe {
            // SAFETY: valid in/out pointer.
            ScreenToClient(hwnd, &mut p)
        };
        p
    };
    pub(crate) fn screen_to_logical(hwnd: HWND, lparam: LPARAM, scale_factor: f32) -> Point<Pixels> => { let p = screen_to_client(hwnd, lparam); logical_point(p.x as f32, p.y as f32, scale_factor) };
    pub(super) fn resize_frame_px(hwnd: HWND) -> (u32, i32) => unsafe {
        // SAFETY: plain DPI metric queries.
        let dpi = GetDpiForWindow(hwnd);
        (dpi, GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi))
    };
    pub(super) fn nul_wide_to_string(units: &[u16]) -> String => String::from_utf16_lossy(&units[..units.iter().position(|&u| u == 0).unwrap_or(units.len())]);
    /// `FOLO_UI_OFFSCREEN=1`: windows open outside every display, are never activated and take no focus.
    pub fn offscreen() -> bool => { static ON: OnceLock<bool> = OnceLock::new(); *ON.get_or_init(|| std::env::var_os("FOLO_UI_OFFSCREEN").is_some_and(|v| v == "1")) };
    /// Milliseconds since this process was created (`GetProcessTimes`).
    pub fn ms_since_process_start() -> f64 => process_age().map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    /// Process CPU time (kernel + user) so far.
    pub fn process_cpu_time() -> std::time::Duration => { let (_, kernel, user) = process_times().unwrap_or_default(); std::time::Duration::from_nanos((kernel + user) * 100) };
    pub(crate) fn generate_uuid(device_name: &[u16]) -> Uuid => Uuid::new_v5(&Uuid::NAMESPACE_DNS, &device_name.iter().flat_map(|u| u.to_be_bytes()).collect::<Vec<u8>>());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowsVersion {
    Win10,
    Win11,
}

impl WindowsVersion {
    pub(crate) fn current() -> Self {
        static VERSION: OnceLock<WindowsVersion> = OnceLock::new();
        *VERSION.get_or_init(|| {
            let mut info = OSVERSIONINFOW {
                dwOSVersionInfoSize: std::mem::size_of::<OSVERSIONINFOW>() as u32,
                ..Default::default()
            };
            // SAFETY: `info` is a valid, sized OSVERSIONINFOW.
            if unsafe { RtlGetVersion(&mut info) }.is_ok() && info.dwBuildNumber >= 22000 {
                Self::Win11
            } else {
                Self::Win10
            }
        })
    }
}

pub(crate) fn system_appearance() -> WindowAppearance {
    let (mut value, mut size) = (1u32, std::mem::size_of::<u32>() as u32);
    // SAFETY: `value` is a u32 and `size` gives its byte length.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some(&mut value as *mut u32 as *mut _),
            Some(&mut size),
        )
    };
    if status.is_ok() && value == 0 { WindowAppearance::Dark } else { WindowAppearance::Light }
}

pub(crate) fn configure_dwm_dark_mode(hwnd: HWND, appearance: WindowAppearance) {
    let dark: BOOL = matches!(appearance, WindowAppearance::Dark | WindowAppearance::VibrantDark).into();
    // SAFETY: `DWMWA_USE_IMMERSIVE_DARK_MODE` takes a `BOOL` of the passed byte size.
    let _ = unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            &dark as *const BOOL as *const _,
            std::mem::size_of::<BOOL>() as u32,
        )
    };
}

#[derive(Clone, Copy)]
struct SharedCursor(isize);

pub(crate) fn load_cursor(style: CursorStyle) -> Option<HCURSOR> {
    static CURSORS: [OnceLock<SharedCursor>; 7] = [const { OnceLock::new() }; 7];
    #[rustfmt::skip]
    let (slot, name) = match style {
        CursorStyle::IBeam | CursorStyle::IBeamCursorForVerticalLayout => (0, IDC_IBEAM),
        CursorStyle::Crosshair => (1, IDC_CROSS),
        CursorStyle::PointingHand | CursorStyle::DragLink => (2, IDC_HAND),
        CursorStyle::ResizeLeft | CursorStyle::ResizeRight | CursorStyle::ResizeLeftRight | CursorStyle::ResizeColumn => (3, IDC_SIZEWE),
        CursorStyle::ResizeUp | CursorStyle::ResizeDown | CursorStyle::ResizeUpDown | CursorStyle::ResizeRow => (4, IDC_SIZENS),
        CursorStyle::OperationNotAllowed => (5, IDC_NO),
        CursorStyle::None => return None,
        _ => (6, IDC_ARROW),
    };
    let cursor = CURSORS[slot].get_or_init(|| {
        // SAFETY: LR_SHARED system cursors are owned by Windows and never destroyed.
        let handle = unsafe { LoadImageW(None, name, IMAGE_CURSOR, 0, 0, LR_DEFAULTSIZE | LR_SHARED) };
        SharedCursor(handle.map(|h| h.0 as isize).unwrap_or(0))
    });
    Some(HCURSOR(cursor.0 as _))
}

/// A connected monitor.
#[derive(Debug, Clone, Copy)]
pub struct WindowsDisplay {
    pub(crate) handle: HMONITOR,
    display_id: DisplayId,
    pub(crate) scale_factor: f32,
    bounds: Bounds<Pixels>,
    physical_bounds: Bounds<DevicePixels>,
    uuid: Uuid,
}

// SAFETY: HMONITOR is an immutable handle identifier valid across threads.
unsafe impl Send for WindowsDisplay {}
// SAFETY: as above; all fields are immutable.
unsafe impl Sync for WindowsDisplay {}

impl WindowsDisplay {
    pub(crate) fn new(display_id: DisplayId) -> Option<Self> {
        let handle = *available_monitors().get(display_id.0 as usize)?;
        Self::with_handle_and_id(handle, display_id).ok()
    }

    pub(crate) fn with_handle(handle: HMONITOR) -> Result<Self> {
        let id = available_monitors()
            .iter()
            .position(|m| m.0 == handle.0)
            .ok_or_else(|| anyhow!("monitor {handle:?} is not connected"))?;
        Self::with_handle_and_id(handle, DisplayId(id as u32))
    }

    fn with_handle_and_id(handle: HMONITOR, display_id: DisplayId) -> Result<Self> {
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: sized MONITORINFOEXW passed through its base MONITORINFO pointer.
        if !unsafe { GetMonitorInfoW(handle, &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) }.as_bool()
        {
            return Err(anyhow!(std::io::Error::last_os_error()));
        }
        let r = info.monitorInfo.rcMonitor;
        let (mut dpi_x, mut dpi_y) = (0, 0);
        // SAFETY: valid out pointers.
        unsafe { GetDpiForMonitor(handle, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }?;
        let scale_factor = dpi_x as f32 / USER_DEFAULT_SCREEN_DPI as f32;
        let physical_size = size(DevicePixels(r.right - r.left), DevicePixels(r.bottom - r.top));
        Ok(Self {
            handle,
            display_id,
            scale_factor,
            bounds: Bounds {
                origin: logical_point(r.left as f32, r.top as f32, scale_factor),
                size: physical_size.to_pixels(scale_factor),
            },
            physical_bounds: Bounds {
                origin: point(DevicePixels(r.left), DevicePixels(r.top)),
                size: physical_size,
            },
            uuid: generate_uuid(&info.szDevice),
        })
    }

    pub(crate) fn primary() -> Option<Self> {
        // SAFETY: plain query.
        let monitor = unsafe { MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) };
        (!monitor.is_invalid()).then(|| Self::with_handle(monitor).ok()).flatten()
    }

    pub(crate) fn all() -> Vec<Rc<dyn PlatformDisplay>> {
        available_monitors()
            .into_iter()
            .enumerate()
            .filter_map(|(i, h)| Self::with_handle_and_id(h, DisplayId(i as u32)).ok())
            .map(|d| Rc::new(d) as Rc<dyn PlatformDisplay>)
            .collect()
    }

    pub(crate) fn contains_center_of(&self, bounds: Bounds<Pixels>) -> bool {
        let c = bounds.center();
        let center = POINT { x: (c.x.0 * self.scale_factor) as i32, y: (c.y.0 * self.scale_factor) as i32 };
        // SAFETY: plain query.
        let monitor = unsafe { MonitorFromPoint(center, MONITOR_DEFAULTTONULL) };
        !monitor.is_invalid() && Self::with_handle(monitor).is_ok_and(|d| d.uuid == self.uuid)
    }

    crate::impl_fns! {
        pub(crate) fn is_connected(handle: HMONITOR) -> bool => available_monitors().contains(&handle);
        pub(crate) fn physical_bounds(&self) -> Bounds<DevicePixels> => self.physical_bounds;
    }
}

impl PlatformDisplay for WindowsDisplay {
    crate::impl_fns! {
        fn id(&self) -> DisplayId => self.display_id;
        fn uuid(&self) -> Result<Uuid> => Ok(self.uuid);
        fn bounds(&self) -> Bounds<Pixels> => self.bounds;
    }
}

fn available_monitors() -> SmallVec<[HMONITOR; 4]> {
    let mut monitors: SmallVec<[HMONITOR; 4]> = SmallVec::new();
    // SAFETY: callback pushes into `monitors`, which lives for the entire call.
    let _ = unsafe {
        EnumDisplayMonitors(None, None, Some(monitor_enum_proc), LPARAM(&mut monitors as *mut _ as isize))
    };
    monitors
}

unsafe extern "system" fn monitor_enum_proc(monitor: HMONITOR, _: HDC, _: *mut RECT, data: LPARAM) -> BOOL {
    // SAFETY: `data` points to `available_monitors`'s SmallVec for the duration of the enumeration.
    unsafe { (*(data.0 as *mut SmallVec<[HMONITOR; 4]>)).push(monitor) };
    BOOL(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_points_cursors_and_displays() {
        let l = LPARAM(((-5i16 as u16 as isize) << 16) | (-3i16 as u16 as isize));
        assert_eq!((l.signed_loword(), l.signed_hiword()), (-3, -5));
        let w = WPARAM(0x0078_0001);
        assert_eq!((w.loword(), w.hiword()), (1, 0x78));
        assert_eq!(logical_point(150., 75., 1.5), point(px(100.), px(50.)));
        assert!(load_cursor(CursorStyle::None).is_none());
        assert!(!load_cursor(CursorStyle::Arrow).unwrap().is_invalid());
        assert_eq!(load_cursor(CursorStyle::ResizeColumn), load_cursor(CursorStyle::ResizeLeft));

        let mut name = [0u16; 32];
        for (i, u) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
            name[i] = u;
        }
        let bytes: Vec<u8> = name.iter().flat_map(|u| u.to_be_bytes()).collect();
        assert_eq!(generate_uuid(&name), Uuid::new_v5(&Uuid::NAMESPACE_DNS, &bytes));
        assert_eq!(generate_uuid(&name).get_version_num(), 5);

        let all = WindowsDisplay::all();
        for (i, d) in all.iter().enumerate() {
            assert_eq!(u32::from(d.id()), i as u32);
            assert!(d.bounds().size.width.0 > 0.);
        }
        if let Some(primary) = WindowsDisplay::primary() {
            assert!(all.iter().any(|d| d.uuid().unwrap() == primary.uuid));
        }
    }
}
