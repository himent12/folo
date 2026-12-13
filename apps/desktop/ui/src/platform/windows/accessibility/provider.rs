//! A flat UIA fragment: the HWND root and its visible controls in Tab order.
#![allow(non_upper_case_globals)] // Windows constants in match patterns.

use super::{
    Node, Shared,
    nullable::{Fragment, FragmentRoot, Simple},
    unavailable,
};
use crate::{
    AccessibleRole::{self, *},
    AccessibleValue,
    window::accessibility::Request,
};
use ::windows::{
    Win32::{
        Foundation::{E_INVALIDARG, E_OUTOFMEMORY, POINT},
        Graphics::Gdi::ClientToScreen,
        System::{
            Com::SAFEARRAY,
            Ole::{SafeArrayCreateVector, SafeArrayDestroy, SafeArrayPutElement},
            Variant::{VARIANT, VT_I4},
        },
        UI::{Accessibility::*, WindowsAndMessaging::IsIconic},
    },
    core::{BOOL, BSTR, Error, HRESULT, IUnknown, IUnknownImpl, Interface, PCWSTR, Result, implement},
};
use std::{ptr, sync::Arc};

#[implement(Simple, Fragment, FragmentRoot)]
struct Root(Arc<Shared>);

#[implement(
    Simple,
    Fragment,
    IInvokeProvider,
    IToggleProvider,
    IValueProvider,
    IRangeValueProvider,
    IExpandCollapseProvider
)]
struct Child(Arc<Shared>, u64);

pub(super) fn root(shared: &Arc<Shared>) -> IRawElementProviderSimple {
    Simple::from(Root(shared.clone())).0
}

pub(super) fn child(shared: &Arc<Shared>, id: u64) -> IRawElementProviderSimple {
    Simple::from(Child(shared.clone(), id)).0
}

// nullable.rs clears the COM output slot before this S_OK is returned.
fn absent<T>() -> Result<T> {
    Err(Error::empty())
}

fn origin(shared: &Shared) -> Result<POINT> {
    let tree = shared.tree.lock();
    if tree.closed {
        return Err(unavailable());
    }
    let mut point = POINT::default();
    // SAFETY: read-only query with a local POINT. The lock excludes HWND invalidation.
    unsafe { ClientToScreen(shared.hwnd(), &mut point) }.ok()?;
    Ok(point)
}

impl Root {
    fn check(&self) -> Result<()> {
        if self.0.tree.lock().closed { Err(unavailable()) } else { Ok(()) }
    }

    fn fragment(&self, id: Option<u64>) -> Result<IRawElementProviderFragment> {
        self.check()?;
        match id {
            Some(id) => child(&self.0, id).cast(),
            None => absent(),
        }
    }
}

impl IRawElementProviderSimple_Impl for Root_Impl {
    fn ProviderOptions(&self) -> Result<ProviderOptions> {
        Ok(ProviderOptions_ServerSideProvider)
    }

    fn GetPatternProvider(&self, _: UIA_PATTERN_ID) -> Result<IUnknown> {
        absent()
    }

    fn GetPropertyValue(&self, _: UIA_PROPERTY_ID) -> Result<VARIANT> {
        self.check()?;
        Ok(VARIANT::default()) // Delegate the window's own properties to the host.
    }

    fn HostRawElementProvider(&self) -> Result<IRawElementProviderSimple> {
        self.check()?;
        // SAFETY: this is the original HWND that answered WM_GETOBJECT. UIA
        // handles a closed window. Release the tree lock before entering COM
        // so a reentrant WM_DESTROY can invalidate the tree without deadlock.
        unsafe { UiaHostProviderFromHwnd(self.0.hwnd()) }
    }
}

impl IRawElementProviderFragment_Impl for Root_Impl {
    fn Navigate(&self, direction: NavigateDirection) -> Result<IRawElementProviderFragment> {
        let id = {
            let tree = self.0.tree.lock();
            match direction {
                NavigateDirection_FirstChild => tree.nodes.first(),
                NavigateDirection_LastChild => tree.nodes.last(),
                _ => None,
            }
            .map(|node| node.id)
        };
        self.fragment(id)
    }

    fn GetRuntimeId(&self) -> Result<*mut SAFEARRAY> {
        Ok(ptr::null_mut()) // UIA supplies the HWND runtime ID.
    }

    fn BoundingRectangle(&self) -> Result<UiaRect> {
        let tree = self.0.tree.lock();
        if tree.closed {
            return Err(unavailable());
        }
        let r = super::super::util::window_rect(self.0.hwnd());
        Ok(UiaRect {
            left: r.left.into(),
            top: r.top.into(),
            width: f64::from(r.right) - f64::from(r.left),
            height: f64::from(r.bottom) - f64::from(r.top),
        })
    }

    fn GetEmbeddedFragmentRoots(&self) -> Result<*mut SAFEARRAY> {
        Ok(ptr::null_mut())
    }

    fn SetFocus(&self) -> Result<()> {
        self.check() // The host owns top-level window activation.
    }

    fn FragmentRoot(&self) -> Result<IRawElementProviderFragmentRoot> {
        self.check()?;
        Ok(self.to_interface::<FragmentRoot>().0)
    }
}

impl IRawElementProviderFragmentRoot_Impl for Root_Impl {
    fn ElementProviderFromPoint(&self, x: f64, y: f64) -> Result<IRawElementProviderFragment> {
        self.check()?;
        let p = origin(&self.0)?;
        let (x, y) = (x - f64::from(p.x), y - f64::from(p.y));
        let id = self
            .0
            .tree
            .lock()
            .nodes
            .iter()
            .rev()
            .find(|node| {
                let r = node.bounds;
                x >= r.left && y >= r.top && x < r.left + r.width && y < r.top + r.height
            })
            .map(|n| n.id);
        if id.is_none() {
            return Ok(self.to_interface::<Fragment>().0);
        }
        self.fragment(id)
    }

    fn GetFocus(&self) -> Result<IRawElementProviderFragment> {
        let id = self.0.tree.lock().focus();
        self.fragment(id)
    }
}

impl Child {
    fn node(&self) -> Result<Node> {
        self.0.tree.lock().node(self.1)
    }
}

impl IRawElementProviderSimple_Impl for Child_Impl {
    fn ProviderOptions(&self) -> Result<ProviderOptions> {
        Ok(ProviderOptions_ServerSideProvider)
    }

    fn GetPatternProvider(&self, pattern: UIA_PATTERN_ID) -> Result<IUnknown> {
        match (self.node()?.role, pattern) {
            (
                Button | StatusButton { .. } | IndexedButton { .. } | Link { .. } | StatusLink { .. },
                UIA_InvokePatternId,
            ) => Ok(self.to_interface::<IInvokeProvider>().into()),
            (Toggle { .. }, UIA_TogglePatternId) => Ok(self.to_interface::<IToggleProvider>().into()),
            (Slider { .. }, UIA_RangeValuePatternId) => Ok(self.to_interface::<IRangeValueProvider>().into()),
            (ComboBox { .. }, UIA_ExpandCollapsePatternId) => {
                Ok(self.to_interface::<IExpandCollapseProvider>().into())
            }
            (
                StatusButton { .. }
                | IndexedButton { .. }
                | StatusLink { .. }
                | Number { .. }
                | Choice { .. }
                | ComboBox { .. }
                | Chart { .. },
                UIA_ValuePatternId,
            ) => Ok(self.to_interface::<IValueProvider>().into()),
            _ => absent(),
        }
    }

    fn GetPropertyValue(&self, property: UIA_PROPERTY_ID) -> Result<VARIANT> {
        let tree = self.0.tree.lock();
        let node = tree.node(self.1)?;
        // Keep the HWND valid through these non-reentrant queries only.
        if property == UIA_IsEnabledPropertyId {
            return Ok((node.enabled && self.0.enabled()).into());
        }
        if property == UIA_IsOffscreenPropertyId {
            // SAFETY: read-only query for a live node's host.
            return Ok(unsafe { IsIconic(self.0.hwnd()) }.as_bool().into());
        }
        let focused = tree.focus() == Some(self.1);
        drop(tree);
        Ok(match property {
            UIA_NamePropertyId => match node.role {
                IndexedButton { number, .. } => format!("{} {number}", node.name).as_str().into(),
                _ => node.name.into(),
            },
            UIA_ControlTypePropertyId => match node.role {
                Button | StatusButton { .. } | IndexedButton { .. } => UIA_ButtonControlTypeId,
                Link { .. } | StatusLink { .. } => UIA_HyperlinkControlTypeId,
                Toggle { .. } => UIA_CheckBoxControlTypeId,
                Number { .. } | Edit => UIA_EditControlTypeId,
                ComboBox { .. } => UIA_ComboBoxControlTypeId,
                Slider { .. } => UIA_SliderControlTypeId,
                Choice { .. } | Chart { .. } => UIA_GroupControlTypeId,
            }
            .0
            .into(),
            UIA_IsKeyboardFocusablePropertyId
            | UIA_IsContentElementPropertyId
            | UIA_IsControlElementPropertyId => true.into(),
            UIA_ValueValuePropertyId => public_text(&node.role).map(VARIANT::from).unwrap_or_default(),
            UIA_ValueIsReadOnlyPropertyId if public_text(&node.role).is_some() => (!node.writable).into(),
            UIA_ExpandCollapseExpandCollapseStatePropertyId if matches!(node.role, ComboBox { .. }) => {
                self.ExpandCollapseState()?.0.into()
            }
            UIA_HelpTextPropertyId => match node.role {
                ComboBox { .. } => "Enter to open or accept, arrows to browse, Escape to close".into(),
                Choice { .. } => "Use the arrow keys to change the selection".into(),
                Chart { help, .. } => help.into(),
                Slider { .. } => {
                    "Use arrows to adjust, Shift for larger steps, Home or End for limits".into()
                }
                _ => VARIANT::default(),
            },
            UIA_HasKeyboardFocusPropertyId => focused.into(),
            UIA_ItemStatusPropertyId if node.role == (Link { current: true }) => "Current page".into(),
            UIA_ItemStatusPropertyId
                if matches!(node.role, StatusButton { .. } | IndexedButton { .. } | StatusLink { .. }) =>
            {
                public_text(&node.role).map(VARIANT::from).unwrap_or_default()
            }
            UIA_ToggleToggleStatePropertyId if matches!(node.role, Toggle { .. }) => {
                self.ToggleState()?.0.into()
            }
            _ => range_property(&node, property).unwrap_or_default(),
        })
    }

    fn HostRawElementProvider(&self) -> Result<IRawElementProviderSimple> {
        absent()
    }
}

impl IRawElementProviderFragment_Impl for Child_Impl {
    fn Navigate(&self, direction: NavigateDirection) -> Result<IRawElementProviderFragment> {
        let tree = self.0.tree.lock();
        let index = tree.nodes.iter().position(|n| n.id == self.1).ok_or_else(unavailable)?;
        let sibling = match direction {
            NavigateDirection_Parent => return root(&self.0).cast(),
            NavigateDirection_NextSibling => tree.nodes.get(index + 1),
            NavigateDirection_PreviousSibling => index.checked_sub(1).and_then(|i| tree.nodes.get(i)),
            _ => None,
        };
        match sibling {
            Some(n) => child(&self.0, n.id).cast(),
            None => absent(),
        }
    }

    fn GetRuntimeId(&self) -> Result<*mut SAFEARRAY> {
        let id = self.node()?.id;
        let parts = [UiaAppendRuntimeId as i32, id as i32, (id >> 32) as i32];
        // SAFETY: one-dimensional array of exactly three i32s. On success UIA owns it,
        // on any failed insertion it is still ours and is released here.
        unsafe {
            let array = SafeArrayCreateVector(VT_I4, 0, parts.len() as u32);
            if array.is_null() {
                return Err(E_OUTOFMEMORY.into());
            }
            for (i, part) in parts.iter().enumerate() {
                if let Err(err) = SafeArrayPutElement(array, &(i as i32), ptr::from_ref(part).cast()) {
                    let _ = SafeArrayDestroy(array);
                    return Err(err);
                }
            }
            Ok(array)
        }
    }

    fn BoundingRectangle(&self) -> Result<UiaRect> {
        let mut bounds = self.node()?.bounds;
        let p = origin(&self.0)?;
        bounds.left += f64::from(p.x);
        bounds.top += f64::from(p.y);
        Ok(bounds)
    }

    fn GetEmbeddedFragmentRoots(&self) -> Result<*mut SAFEARRAY> {
        Ok(ptr::null_mut())
    }

    fn SetFocus(&self) -> Result<()> {
        self.0.request(self.1, Request::Focus(self.1))
    }

    fn FragmentRoot(&self) -> Result<IRawElementProviderFragmentRoot> {
        self.node()?;
        root(&self.0).cast()
    }
}

impl IInvokeProvider_Impl for Child_Impl {
    fn Invoke(&self) -> Result<()> {
        if !matches!(
            self.node()?.role,
            Button | StatusButton { .. } | IndexedButton { .. } | Link { .. } | StatusLink { .. }
        ) {
            return Err(unavailable());
        }
        self.0.request(self.1, Request::Activate(self.1))
    }
}

impl IToggleProvider_Impl for Child_Impl {
    fn Toggle(&self) -> Result<()> {
        self.ToggleState()?;
        self.0.request(self.1, Request::Activate(self.1))
    }

    fn ToggleState(&self) -> Result<ToggleState> {
        match self.node()?.role {
            Toggle { on: true } => Ok(ToggleState_On),
            Toggle { on: false } => Ok(ToggleState_Off),
            _ => Err(unavailable()),
        }
    }
}

fn public_text(role: &AccessibleRole) -> Option<&str> {
    match role {
        StatusButton { value }
        | IndexedButton { value, .. }
        | StatusLink { value }
        | Number { value }
        | Choice { value, .. }
        | ComboBox { value, .. }
        | Chart { value, .. } => Some(value),
        _ => None,
    }
}

fn read_only() -> Error {
    Error::from_hresult(HRESULT(UIA_E_INVALIDOPERATION as i32))
}

impl IValueProvider_Impl for Child_Impl {
    fn Value(&self) -> Result<BSTR> {
        public_text(&self.node()?.role).map(BSTR::from).ok_or_else(unavailable)
    }

    fn IsReadOnly(&self) -> Result<BOOL> {
        let node = self.node()?;
        public_text(&node.role).ok_or_else(unavailable)?;
        Ok((!node.writable).into())
    }

    fn SetValue(&self, val: &PCWSTR) -> Result<()> {
        let node = self.node()?;
        if !node.writable || !matches!(node.role, Number { .. }) {
            return Err(read_only());
        }
        if val.is_null() {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: UIA supplies a NUL-terminated input buffer valid during this call.
        let units = unsafe { val.as_wide() };
        if units.len() > 64 {
            return Err(E_INVALIDARG.into());
        }
        let text = String::from_utf16(units).map_err(|_| Error::from(E_INVALIDARG))?;
        if !text.is_empty() && !text.parse::<f64>().is_ok_and(f64::is_finite) {
            return Err(E_INVALIDARG.into());
        }
        self.0.request(self.1, Request::SetValue(self.1, AccessibleValue::Number(text.into())))
    }
}

impl IExpandCollapseProvider_Impl for Child_Impl {
    fn ExpandCollapseState(&self) -> Result<ExpandCollapseState> {
        match self.node()?.role {
            ComboBox { expanded: true, .. } => Ok(ExpandCollapseState_Expanded),
            ComboBox { expanded: false, .. } => Ok(ExpandCollapseState_Collapsed),
            _ => Err(unavailable()),
        }
    }

    fn Expand(&self) -> Result<()> {
        self.ExpandCollapseState()?;
        self.0.request(self.1, Request::Expand(self.1, true))
    }

    fn Collapse(&self) -> Result<()> {
        self.ExpandCollapseState()?;
        self.0.request(self.1, Request::Expand(self.1, false))
    }
}

fn range_property(node: &Node, property: UIA_PROPERTY_ID) -> Option<VARIANT> {
    let Slider { value, min, max, step } = node.role else { return None };
    Some(match property {
        UIA_RangeValueValuePropertyId => f64::from(value).into(),
        UIA_RangeValueMaximumPropertyId => f64::from(max).into(),
        UIA_RangeValueMinimumPropertyId => f64::from(min).into(),
        UIA_RangeValueSmallChangePropertyId => f64::from(step).into(),
        UIA_RangeValueLargeChangePropertyId => (10. * f64::from(step)).into(),
        UIA_RangeValueIsReadOnlyPropertyId => (!node.writable).into(),
        _ => return None,
    })
}

impl Child {
    fn slider(&self) -> Result<(bool, f32, f32, f32, f32)> {
        let node = self.node()?;
        let Slider { value, min, max, step } = node.role else { return Err(unavailable()) };
        Ok((node.writable, value, min, max, step))
    }
}

#[rustfmt::skip]
impl IRangeValueProvider_Impl for Child_Impl {
    fn Value(&self) -> Result<f64> { Ok(self.slider()?.1.into()) }
    fn IsReadOnly(&self) -> Result<BOOL> { Ok((!self.slider()?.0).into()) }
    fn Maximum(&self) -> Result<f64> { Ok(self.slider()?.3.into()) }
    fn Minimum(&self) -> Result<f64> { Ok(self.slider()?.2.into()) }
    fn SmallChange(&self) -> Result<f64> { Ok(self.slider()?.4.into()) }
    fn LargeChange(&self) -> Result<f64> { Ok(f64::from(self.slider()?.4) * 10.) }
    fn SetValue(&self, val: f64) -> Result<()> {
        let (writable, _, min, max, _) = self.slider()?;
        if !writable { return Err(read_only()); }
        if !(f64::from(min)..=f64::from(max)).contains(&val) { return Err(E_INVALIDARG.into()); }
        self.0.request(self.1, Request::SetValue(self.1, AccessibleValue::Range(val as f32)))
    }
}

pub(super) fn raise_changes(child: &IRawElementProviderSimple, old: &AccessibleRole, new: &AccessibleRole) {
    let raise = |property, a: VARIANT, b: VARIANT| {
        // SAFETY: this live child and the two property values outlive the synchronous call.
        unsafe {
            let _ = UiaRaiseAutomationPropertyChangedEvent(child, property, &a, &b);
        }
    };
    if let (Some(a), Some(b)) = (public_text(old), public_text(new))
        && a != b
    {
        raise(UIA_ValueValuePropertyId, a.into(), b.into());
        if matches!(new, StatusButton { .. } | IndexedButton { .. } | StatusLink { .. }) {
            raise(UIA_ItemStatusPropertyId, a.into(), b.into());
        }
    }
    match (old, new) {
        (Toggle { on: a }, Toggle { on: b }) => {
            raise(UIA_ToggleToggleStatePropertyId, i32::from(*a).into(), i32::from(*b).into())
        }
        (ComboBox { expanded: a, .. }, ComboBox { expanded: b, .. }) if a != b => {
            raise(UIA_ExpandCollapseExpandCollapseStatePropertyId, i32::from(*a).into(), i32::from(*b).into())
        }
        (Slider { value: a, min: lo, max: hi, .. }, Slider { value: b, min, max, .. }) => {
            for (property, before, after) in [
                (UIA_RangeValueValuePropertyId, a, b),
                (UIA_RangeValueMinimumPropertyId, lo, min),
                (UIA_RangeValueMaximumPropertyId, hi, max),
            ] {
                if before != after {
                    raise(property, f64::from(*before).into(), f64::from(*after).into());
                }
            }
        }
        _ => {}
    }
}
