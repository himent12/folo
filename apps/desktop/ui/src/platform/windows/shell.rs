// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/{platform.rs, clipboard.rs, window.rs}
//! Win32 shell & data exchange: `open_target`, `reveal_in_explorer`, common file dialogs
//! (`IFileOpenDialog`/`IFileSaveDialog`), clipboard (`CF_UNICODETEXT` + metadata), and OLE file drops.

use super::util::logical_point;
use super::window::WindowInner;
use crate::{
    ClipboardEntry, ClipboardItem, ExternalPaths, FileDropEvent, PathPromptOptions, Pixels, PlatformInput,
    Point,
};
use ::windows::Win32::Foundation::{
    ERROR_FILE_NOT_FOUND, GlobalFree, HANDLE, HGLOBAL, HWND, POINT, POINTL, S_OK,
};
use ::windows::Win32::Graphics::Gdi::ScreenToClient;
use ::windows::Win32::System::Com::{
    CLSCTX_ALL, CoCreateInstance, CoTaskMemFree, DVASPECT_CONTENT, FORMATETC, IDataObject, TYMED_HGLOBAL,
};
use ::windows::Win32::System::DataExchange::*;
use ::windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock};
use ::windows::Win32::System::Ole::*;
use ::windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS;
use ::windows::Win32::UI::Shell::Common::{COMDLG_FILTERSPEC, ITEMIDLIST};
use ::windows::Win32::UI::Shell::*;
use ::windows::Win32::UI::WindowsAndMessaging::SW_SHOWDEFAULT;
use ::windows::core::{HSTRING, PCWSTR, Ref, implement, w};
use anyhow::{Result, anyhow};
use smallvec::SmallVec;
use std::ffi::{OsStr, OsString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Component, Path, PathBuf};
use std::rc::{Rc, Weak};
use std::sync::OnceLock;

const VERBATIM_PREFIX: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];

fn is_verbatim_prefix(path: &Path) -> bool {
    path.as_os_str().encode_wide().take(4).eq(VERBATIM_PREFIX)
}

fn is_dos_device_name(seg: &[u16]) -> bool {
    let stem = seg.split(|&u| u == b'.' as u16).next().unwrap_or(seg);
    if !matches!(stem.len(), 3 | 4) {
        return false;
    }
    let mut buf = [0u8; 4];
    for (dst, &u) in buf.iter_mut().zip(stem) {
        if u > 0x7F {
            return false;
        }
        *dst = (u as u8).to_ascii_uppercase();
    }
    match &buf[..stem.len()] {
        b"CON" | b"PRN" | b"AUX" | b"NUL" => true,
        [b'C', b'O', b'M', d] | [b'L', b'P', b'T', d] => (b'1'..=b'9').contains(d),
        _ => false,
    }
}

fn has_dos_unsafe_component(units: &[u16]) -> bool {
    units.contains(&(b'/' as u16))
        || units.split(|&u| u == b'\\' as u16).any(|seg| {
            !seg.is_empty()
                && (matches!(seg.last().copied(), Some(u) if u == b'.' as u16 || u == b' ' as u16)
                    || is_dos_device_name(seg))
        })
}

/// Strips `\\?\` only for DOS drive or UNC paths whose meaning survives DOS normalization.
fn normalize_shell_path(path: &Path) -> PathBuf {
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    let Some(after) = wide.strip_prefix(&VERBATIM_PREFIX) else {
        return path.to_path_buf();
    };
    let eq_ci = |u: u16, upper: u8| u == upper as u16 || u == upper.to_ascii_lowercase() as u16;
    if after.len() > 4
        && eq_ci(after[0], b'U')
        && eq_ci(after[1], b'N')
        && eq_ci(after[2], b'C')
        && after[3] == b'\\' as u16
        && !has_dos_unsafe_component(&after[4..])
    {
        let mut out = Vec::with_capacity(after.len() - 2);
        out.extend_from_slice(&[b'\\' as u16, b'\\' as u16]);
        out.extend_from_slice(&after[4..]);
        return PathBuf::from(OsString::from_wide(&out));
    }
    if after.len() >= 3
        && matches!(after[0], 0x41..=0x5A | 0x61..=0x7A)
        && after[1] == b':' as u16
        && after[2] == b'\\' as u16
        && !has_dos_unsafe_component(&after[3..])
    {
        return PathBuf::from(OsString::from_wide(after));
    }
    path.to_path_buf()
}

fn to_backslashes(path: &Path) -> PathBuf {
    let wide: Vec<u16> =
        path.as_os_str().encode_wide().map(|u| if u == b'/' as u16 { b'\\' as u16 } else { u }).collect();
    PathBuf::from(OsString::from_wide(&wide))
}

fn validate_and_slash(target: &Path) -> Result<(PathBuf, bool)> {
    if target.as_os_str().is_empty() {
        return Err(anyhow!("cannot reveal an empty path"));
    }
    let normalized = normalize_shell_path(target);
    if is_verbatim_prefix(&normalized) {
        return Err(anyhow!("cannot reveal unsupported verbatim path {}", target.display()));
    }
    let slashed = to_backslashes(&normalized);
    let (mut has_prefix, mut has_root) = (false, false);
    for comp in slashed.components() {
        match comp {
            Component::Prefix(_) => has_prefix = true,
            Component::RootDir => has_root = true,
            _ => break,
        }
    }
    if has_prefix && !has_root {
        return Err(anyhow!("cannot reveal drive-relative path {}", target.display()));
    }
    Ok((slashed, has_prefix))
}

fn collapse_dots(path: &Path) -> PathBuf {
    let (mut out, mut depth) = (PathBuf::new(), 0usize);
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir | Component::ParentDir if depth == 0 => {}
            Component::ParentDir => {
                out.pop();
                depth -= 1;
            }
            Component::CurDir => {}
            Component::Normal(part) => {
                out.push(part);
                depth += 1;
            }
        }
    }
    out
}

#[derive(Debug, PartialEq, Eq)]
enum RevealPlan {
    SelectInParent { dir: PathBuf, target: PathBuf },
    OpenDirectly(PathBuf),
}

fn plan_reveal_with_cwd(target: &Path, cwd: Option<&Path>) -> Result<RevealPlan> {
    let (slashed, has_prefix) = validate_and_slash(target)?;
    let resolved = if !has_prefix {
        let base =
            cwd.ok_or_else(|| anyhow!("no working directory for relative path {}", target.display()))?;
        let base = normalize_shell_path(base);
        if is_verbatim_prefix(&base) {
            return Err(anyhow!("cannot reveal relative path against verbatim cwd {}", base.display()));
        }
        to_backslashes(&base).join(&slashed)
    } else {
        slashed
    };
    let collapsed = collapse_dots(&resolved);
    match collapsed.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            Ok(RevealPlan::SelectInParent { dir: dir.to_path_buf(), target: collapsed })
        }
        None => Ok(RevealPlan::OpenDirectly(collapsed)),
        Some(_) => Err(anyhow!("no parent folder for {}", collapsed.display())),
    }
}

fn prepare_reveal(target: &Path) -> Result<RevealPlan> {
    let (slashed, _) = validate_and_slash(target)?;
    plan_reveal_with_cwd(&std::path::absolute(&slashed)?, None)
}

fn shell_execute(verb: PCWSTR, target: &OsStr) -> Result<()> {
    // SAFETY: verb is a static wide literal and HSTRING outlives ShellExecuteW.
    let ret = unsafe { ShellExecuteW(None, verb, &HSTRING::from(target), None, None, SW_SHOWDEFAULT) };
    if ret.0 as isize <= 32 {
        Err(anyhow!("ShellExecuteW failed (code {}): {}", ret.0 as isize, std::io::Error::last_os_error()))
    } else {
        Ok(())
    }
}

pub(crate) fn open_target(target: impl AsRef<OsStr>) -> Result<()> {
    shell_execute(w!("open"), target.as_ref())
}

fn open_folder(dir: &Path) -> Result<()> {
    if !dir.is_dir() {
        return Err(anyhow!("not a directory: {}", dir.display()));
    }
    shell_execute(w!("explore"), dir.as_os_str())
}

pub(crate) fn reveal_in_explorer(target: &Path) -> Result<()> {
    let (dir, target) = match prepare_reveal(target)? {
        RevealPlan::OpenDirectly(path) => return open_folder(&path),
        RevealPlan::SelectInParent { dir, target } => (dir, target),
    };
    if !dir.is_dir() {
        return Err(anyhow!("parent is not a directory: {}", dir.display()));
    }
    // SAFETY: COM calls on the shell desktop folder; every allocated PIDL is freed below.
    unsafe {
        let desktop = SHGetDesktopFolder()?;
        let parse = |path: &Path| -> Result<*mut ITEMIDLIST> {
            let mut item = std::ptr::null_mut();
            desktop.ParseDisplayName(
                HWND::default(),
                None,
                &HSTRING::from(path),
                None,
                &mut item,
                std::ptr::null_mut(),
            )?;
            Ok(item)
        };
        let dir_item = parse(&dir)?;
        let file_item = match parse(&target) {
            Ok(item) => item,
            Err(_) => {
                CoTaskMemFree(Some(dir_item as _));
                return open_folder(&dir);
            }
        };
        let highlight = [ILFindLastID(file_item as *const ITEMIDLIST) as *const ITEMIDLIST];
        let result = SHOpenFolderAndSelectItems(dir_item, Some(&highlight), 0);
        CoTaskMemFree(Some(dir_item as _));
        CoTaskMemFree(Some(file_item as _));
        match result {
            Ok(()) => Ok(()),
            Err(e)
                if e.code().0 == ERROR_FILE_NOT_FOUND.to_hresult().0
                    || e.code().0 == ERROR_FILE_NOT_FOUND.0 as i32 =>
            {
                open_folder(&dir)
            }
            Err(e) => Err(anyhow!("cannot reveal {}: {e}", target.display())),
        }
    }
}

unsafe fn shell_item_path(item: &IShellItem) -> Result<PathBuf> {
    // SAFETY: caller owns a valid IShellItem; PWSTR returned by GetDisplayName is freed via CoTaskMemFree.
    unsafe {
        let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
        let path = name.to_string();
        CoTaskMemFree(Some(name.0 as _));
        Ok(PathBuf::from(path?))
    }
}

pub(crate) fn file_open_dialog(
    options: &PathPromptOptions,
    owner: Option<HWND>,
) -> Result<Option<Vec<PathBuf>>> {
    // SAFETY: COM calls on a dialog owned by this function; strings outlive each call.
    unsafe {
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_ALL)?;
        let mut flags = FOS_FILEMUSTEXIST;
        if options.multiple {
            flags |= FOS_ALLOWMULTISELECT;
        }
        if options.directories {
            flags |= FOS_PICKFOLDERS;
        }
        dialog.SetOptions(flags)?;
        if let Some(prompt) = &options.prompt {
            dialog.SetOkButtonLabel(&HSTRING::from(prompt.as_ref()))?;
        }
        if dialog.Show(owner).is_err() {
            return Ok(None);
        }
        let results = dialog.GetResults()?;
        let count = results.GetCount()?;
        if count == 0 {
            return Ok(None);
        }
        let mut paths = Vec::with_capacity(count as usize);
        for i in 0..count {
            paths.push(shell_item_path(&results.GetItemAt(i)?)?);
        }
        Ok(Some(paths))
    }
}

pub(crate) fn file_save_dialog(
    directory: &Path,
    suggested_name: Option<&str>,
    owner: Option<HWND>,
) -> Result<Option<PathBuf>> {
    // SAFETY: as in `file_open_dialog`.
    unsafe {
        let dialog: IFileSaveDialog = CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)?;
        if !directory.as_os_str().is_empty()
            && let Ok(full) = directory.canonicalize()
            && let Ok(folder) = SHCreateItemFromParsingName::<_, _, IShellItem>(
                &HSTRING::from(normalize_shell_path(&full).as_path()),
                None,
            )
        {
            let _ = dialog.SetFolder(&folder);
        }
        if let Some(name) = suggested_name {
            let _ = dialog.SetFileName(&HSTRING::from(name));
        }
        dialog.SetFileTypes(&[COMDLG_FILTERSPEC { pszName: w!("All files"), pszSpec: w!("*.*") }])?;
        if dialog.Show(owner).is_err() {
            return Ok(None);
        }
        Ok(Some(shell_item_path(&dialog.GetResult()?)?))
    }
}

// --- Clipboard (CF_UNICODETEXT + GPUI private metadata format) ---

fn hash_format() -> u32 {
    static F: OnceLock<u32> = OnceLock::new();
    // SAFETY: registering a constant wide format name.
    *F.get_or_init(|| unsafe { RegisterClipboardFormatW(w!("GPUI internal text hash")) })
}

fn metadata_format() -> u32 {
    static F: OnceLock<u32> = OnceLock::new();
    // SAFETY: registering a constant wide format name.
    *F.get_or_init(|| unsafe { RegisterClipboardFormatW(w!("GPUI internal metadata")) })
}

fn text_hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

fn with_clipboard<T>(owner: HWND, f: impl FnOnce() -> T) -> Option<T> {
    for attempt in 0..5 {
        // SAFETY: our own window as clipboard owner; paired with CloseClipboard below.
        if unsafe { OpenClipboard(Some(owner)) }.is_ok() {
            let result = f();
            // SAFETY: we opened the clipboard above.
            let _ = unsafe { CloseClipboard() };
            return Some(result);
        }
        std::thread::sleep(std::time::Duration::from_millis(2 << attempt));
    }
    None
}

pub(crate) fn write_to_clipboard(owner: HWND, item: ClipboardItem) {
    let _ = with_clipboard(owner, || -> Result<()> {
        // SAFETY: the clipboard is open.
        unsafe { EmptyClipboard() }?;
        let Some(ClipboardEntry::String(string)) = item.entries().first() else { return Ok(()) };
        let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
        set_clipboard_data(&wide(&string.text), CF_UNICODETEXT.0 as u32)?;
        if let Some(metadata) = &string.metadata {
            set_clipboard_data(&text_hash(&string.text).to_ne_bytes(), hash_format())?;
            set_clipboard_data(&wide(metadata), metadata_format())?;
        }
        Ok(())
    });
}

pub(crate) fn read_from_clipboard(owner: HWND) -> Option<ClipboardItem> {
    with_clipboard(owner, || {
        let text = read_clipboard_wide(CF_UNICODETEXT.0 as u32)?;
        let metadata = read_clipboard_bytes(hash_format())
            .filter(|h| h.len() >= 8 && h[..8] == text_hash(&text).to_ne_bytes())
            .and_then(|_| read_clipboard_wide(metadata_format()));
        Some(match metadata {
            Some(metadata) => ClipboardItem::new_string_with_metadata(text, metadata),
            None => ClipboardItem::new_string(text),
        })
    })
    .flatten()
}

struct Global(HGLOBAL);
impl Drop for Global {
    fn drop(&mut self) {
        // SAFETY: block allocated by us and not transferred to the clipboard.
        let _ = unsafe { GlobalFree(Some(self.0)) };
    }
}

fn set_clipboard_data<T: Copy>(data: &[T], format: u32) -> Result<()> {
    let bytes = std::mem::size_of_val(data);
    // SAFETY: moveable allocation locked, filled, unlocked; guard frees on error, forget transfers ownership.
    unsafe {
        let global = Global(GlobalAlloc(GMEM_MOVEABLE, bytes)?);
        let ptr = GlobalLock(global.0);
        if ptr.is_null() {
            return Err(anyhow!("GlobalLock failed"));
        }
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, ptr as *mut u8, bytes);
        let _ = GlobalUnlock(global.0);
        SetClipboardData(format, Some(HANDLE(global.0.0)))?;
        std::mem::forget(global);
    }
    Ok(())
}

fn read_clipboard_bytes(format: u32) -> Option<Vec<u8>> {
    // SAFETY: clipboard is open; handle is owned by the clipboard and locked only during copy.
    unsafe {
        IsClipboardFormatAvailable(format).ok()?;
        let global = HGLOBAL(GetClipboardData(format).ok()?.0);
        let (size, ptr) = (GlobalSize(global), GlobalLock(global));
        if ptr.is_null() {
            return None;
        }
        let bytes = std::slice::from_raw_parts(ptr as *const u8, size).to_vec();
        let _ = GlobalUnlock(global);
        Some(bytes)
    }
}

fn read_clipboard_wide(format: u32) -> Option<String> {
    let bytes = read_clipboard_bytes(format)?;
    let units: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
    let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
    Some(String::from_utf16_lossy(&units[..end]))
}

// --- OLE file drag and drop (CF_HDROP + IDropTargetHelper) ---

pub(crate) fn register_drop_target(window: &Rc<WindowInner>) {
    let target: IDropTarget = DropTarget(Rc::downgrade(window)).into();
    // SAFETY: our window on its creating thread; OLE holds its own COM reference.
    let _ = unsafe { RegisterDragDrop(window.hwnd, &target) };
}

pub(crate) fn revoke_drop_target(window: &WindowInner) {
    // SAFETY: revoking our window's drop target (idempotent if already revoked).
    let _ = unsafe { RevokeDragDrop(window.hwnd) };
}

fn hdrop_format() -> FORMATETC {
    FORMATETC {
        cfFormat: CF_HDROP.0,
        ptd: std::ptr::null_mut(),
        dwAspect: DVASPECT_CONTENT.0,
        lindex: -1,
        tymed: TYMED_HGLOBAL.0 as u32,
    }
}

#[implement(IDropTarget)]
struct DropTarget(Weak<WindowInner>);

impl DropTarget {
    fn send(&self, input: PlatformInput) {
        if let Some(w) = self.0.upgrade() {
            w.dispatch_input(input);
        }
    }
    fn position(&self, pt: &POINTL) -> Point<Pixels> {
        let Some(w) = self.0.upgrade() else { return Point::default() };
        let mut p = POINT { x: pt.x, y: pt.y };
        // SAFETY: valid in/out pointer.
        let _ = unsafe { ScreenToClient(w.hwnd, &mut p) };
        logical_point(p.x as f32, p.y as f32, w.state.borrow().scale_factor)
    }
    fn helper(&self) -> Option<IDropTargetHelper> {
        self.0.upgrade().and_then(|w| w.shared.drop_helper())
    }
}

fn set_effect(effect: *mut DROPEFFECT, value: DROPEFFECT) {
    if !effect.is_null() {
        // SAFETY: OLE provides a valid out pointer for the duration of the call; non-null checked.
        unsafe { *effect = value };
    }
}

fn dropped_paths(data: &IDataObject) -> Option<SmallVec<[PathBuf; 2]>> {
    let format = hdrop_format();
    // SAFETY: COM calls on the shell's IDataObject; `medium` is released via ReleaseStgMedium below.
    unsafe {
        if data.QueryGetData(&format) != S_OK {
            return None;
        }
        let mut medium = data.GetData(&format).ok()?;
        let mut paths = SmallVec::new();
        if !medium.u.hGlobal.is_invalid() {
            let hdrop = HDROP(medium.u.hGlobal.0);
            for i in 0..DragQueryFileW(hdrop, u32::MAX, None) {
                let len = DragQueryFileW(hdrop, i, None) as usize;
                let mut buf = vec![0u16; len + 1];
                if DragQueryFileW(hdrop, i, Some(&mut buf)) > 0 {
                    paths.push(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
                }
            }
        }
        ReleaseStgMedium(&mut medium);
        Some(paths)
    }
}

#[allow(non_snake_case)]
impl IDropTarget_Impl for DropTarget_Impl {
    fn DragEnter(
        &self,
        data: Ref<IDataObject>,
        _: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> ::windows::core::Result<()> {
        let data = data.ok()?;
        let paths = dropped_paths(data);
        let accepted = if paths.is_some() { DROPEFFECT_COPY } else { DROPEFFECT_NONE };
        set_effect(effect, accepted);
        if let Some(paths) = paths {
            self.send(PlatformInput::FileDrop(FileDropEvent::Entered {
                position: self.position(pt),
                paths: ExternalPaths(paths),
            }));
        }
        if let (Some(helper), Some(w)) = (self.helper(), self.0.upgrade()) {
            // SAFETY: draws the shell drag image over our live window.
            let _ = unsafe { helper.DragEnter(w.hwnd, data, &POINT { x: pt.x, y: pt.y }, accepted) };
        }
        Ok(())
    }

    fn DragOver(
        &self,
        _: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> ::windows::core::Result<()> {
        set_effect(effect, DROPEFFECT_COPY);
        if let Some(helper) = self.helper() {
            // SAFETY: updates the shell drag image position.
            let _ = unsafe { helper.DragOver(&POINT { x: pt.x, y: pt.y }, DROPEFFECT_COPY) };
        }
        self.send(PlatformInput::FileDrop(FileDropEvent::Pending { position: self.position(pt) }));
        Ok(())
    }

    fn DragLeave(&self) -> ::windows::core::Result<()> {
        if let Some(helper) = self.helper() {
            // SAFETY: ends the shell drag image.
            let _ = unsafe { helper.DragLeave() };
        }
        self.send(PlatformInput::FileDrop(FileDropEvent::Exited));
        Ok(())
    }

    fn Drop(
        &self,
        data: Ref<IDataObject>,
        _: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> ::windows::core::Result<()> {
        let data = data.ok()?;
        set_effect(effect, DROPEFFECT_COPY);
        if let Some(helper) = self.helper() {
            // SAFETY: completes the shell drag image drop.
            let _ = unsafe { helper.Drop(data, &POINT { x: pt.x, y: pt.y }, DROPEFFECT_COPY) };
        }
        self.send(PlatformInput::FileDrop(FileDropEvent::Submit { position: self.position(pt) }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::windows::Win32::Foundation::TRUE;
    use ::windows::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize, STGMEDIUM, STGMEDIUM_0,
    };
    use std::mem::ManuallyDrop;

    #[test]
    fn shell_paths_reveal_hash_and_file_drop() {
        #[rustfmt::skip]
        let norm_cases = [
            (r"\\?\D:\folo\models\best.folo", r"D:\folo\models\best.folo"),
            (r"\\?\UNC\server\share\runs\best.folo", r"\\server\share\runs\best.folo"),
            (r"\\?\unc\server\share\dir", r"\\server\share\dir"), (r"C:\plain\path.txt", r"C:\plain\path.txt"),
            (r"\\?\Volume{1234}\dir\file", r"\\?\Volume{1234}\dir\file"),
            (r"\\?\C:\dir\file.", r"\\?\C:\dir\file."), (r"\\?\C:\dir\trailing ", r"\\?\C:\dir\trailing "),
            (r"\\?\C:\runs\NUL.txt", r"\\?\C:\runs\NUL.txt"), (r"\\?\C:\runs\com1.log", r"\\?\C:\runs\com1.log"),
            (r"\\?\C:\runs\CON", r"\\?\C:\runs\CON"), (r"\\?\C:\runs\null.txt", r"C:\runs\null.txt"),
        ];
        for (input, want) in norm_cases {
            assert_eq!(normalize_shell_path(Path::new(input)), PathBuf::from(want), "{input}");
        }
        assert_eq!(text_hash(""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(text_hash("a"), text_hash("b"));

        let sel = |d: &str, t: &str| RevealPlan::SelectInParent { dir: d.into(), target: t.into() };
        let open = |p: &str| RevealPlan::OpenDirectly(p.into());
        #[rustfmt::skip]
        let reveal_cases = [
            (r"\\?\C:\folo\models\best.folo", None, sel(r"C:\folo\models", r"C:\folo\models\best.folo")),
            ("D:/folo/models/m.onnx", None, sel(r"D:\folo\models", r"D:\folo\models\m.onnx")),
            (r"D:\work\sub\..\best.folo", None, sel(r"D:\work", r"D:\work\best.folo")),
            (r"D:\work\..", None, open(r"D:\")), (r"\\?\C:\", None, open(r"C:\")),
            (r"\\?\UNC\server\share", None, open(r"\\server\share")),
            ("runs/exp1/best.folo", Some(r"D:\work"), sel(r"D:\work\runs\exp1", r"D:\work\runs\exp1\best.folo")),
            (r"\models\best.folo", Some(r"D:\work"), sel(r"D:\models", r"D:\models\best.folo")),
        ];
        for (input, cwd, want) in reveal_cases {
            assert_eq!(plan_reveal_with_cwd(Path::new(input), cwd.map(Path::new)).unwrap(), want, "{input}");
        }
        #[rustfmt::skip]
        let bad_cases = [
            (r"\\?\Volume{1234}\dir\file", Some(r"D:\work")), (r"\\?\C:\dir\file.", Some(r"D:\work")),
            (r"C:best.folo", Some(r"D:\work")), ("best.folo", None), ("", Some(r"D:\work")),
        ];
        for (input, cwd) in bad_cases {
            assert!(plan_reveal_with_cwd(Path::new(input), cwd.map(Path::new)).is_err(), "{input}");
        }
        for bad in [r"C:best.folo", r"\\?\C:\runs\NUL.txt", r"\\?\Volume{1234}\dir\file"] {
            assert!(prepare_reveal(Path::new(bad)).is_err(), "{bad}");
        }

        // SAFETY: thread-local COM init paired with CoUninitialize below; allocates DROPFILES + UTF-16 list.
        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok().unwrap();
            let paths = [r"C:\images\a.png", r"D:\data\ünïcødé bild.jpg"];
            let mut wide: Vec<u16> = paths.iter().flat_map(|p| p.encode_utf16().chain(Some(0))).collect();
            wide.push(0);
            let header = std::mem::size_of::<DROPFILES>();
            let block = GlobalAlloc(GMEM_MOVEABLE, header + wide.len() * 2).unwrap();
            let at = GlobalLock(block) as *mut u8;
            at.cast::<DROPFILES>().write(DROPFILES {
                pFiles: header as u32,
                fWide: TRUE,
                ..Default::default()
            });
            std::ptr::copy_nonoverlapping(wide.as_ptr(), at.add(header).cast::<u16>(), wide.len());
            let _ = GlobalUnlock(block);
            let data: IDataObject = SHCreateDataObject(None, None, None).unwrap();
            let medium = STGMEDIUM {
                tymed: TYMED_HGLOBAL.0 as u32,
                u: STGMEDIUM_0 { hGlobal: HGLOBAL(block.0) },
                pUnkForRelease: ManuallyDrop::new(None),
            };
            data.SetData(&hdrop_format(), &medium, true).unwrap();
            let got = dropped_paths(&data).expect("CF_HDROP is there");
            assert_eq!(got.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(), paths);
            let empty: IDataObject = SHCreateDataObject(None, None, None).unwrap();
            assert!(dropped_paths(&empty).is_none());
            CoUninitialize();
        }
    }
}
