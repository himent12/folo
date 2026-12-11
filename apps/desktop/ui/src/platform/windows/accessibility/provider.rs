//! A flat UIA fragment: the HWND root and its visible controls in Tab order.
#![allow(non_upper_case_globals)] // Windows constants in match patterns.

use super::{Node, Shared, unavailable};
use crate::AccessibleRole::{Button, Link, Toggle};
use ::windows::{
    Win32::{
        Foundation::{E_OUTOFMEMORY, POINT},
        Graphics::Gdi::ClientToScreen,
        System::{
            Com::SAFEARRAY,
            Ole::{SafeArrayCreateVector, SafeArrayDestroy, SafeArrayPutElement},
            Variant::{VARIANT, VT_I4},
        },
        UI::{Accessibility::*, WindowsAndMessaging::IsIconic},
    },
    core::{Error, IUnknown, IUnknownImpl, Interface, Result, implement},
};
use std::{ptr, sync::Arc};

#[implement(IRawElementProviderSimple, IRawElementProviderFragment, IRawElementProviderFragmentRoot)]
struct Root(Arc<Shared>);

#[implement(IRawElementProviderSimple, IRawElementProviderFragment, IInvokeProvider, IToggleProvider)]
struct Child(Arc<Shared>, u64);

pub(super) fn root(shared: &Arc<Shared>) -> IRawElementProviderSimple {
    Root(shared.clone()).into()
}

pub(super) fn child(shared: &Arc<Shared>, id: u64) -> IRawElementProviderSimple {
    Child(shared.clone(), id).into()
}

// windows-rs projects nullable COM out parameters as Result<Interface>. Error::empty()
// returns S_OK with the caller's null interface untouched (no sibling, pattern, host, etc.).
fn absent<T>() -> Result<T> {
    Err(Error::empty())
}

fn origin(shared: &Shared) -> Result<POINT> {
    let mut point = POINT::default();
    // SAFETY: query only. HWND is owned by the window thread, POINT is local.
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
        // SAFETY: this is the original HWND that answered WM_GETOBJECT.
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
        self.check()?;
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
        Ok(self.to_interface())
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
            return Ok(self.to_interface());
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
            (Button | Link { .. }, UIA_InvokePatternId) => Ok(self.to_interface::<IInvokeProvider>().into()),
            (Toggle { .. }, UIA_TogglePatternId) => Ok(self.to_interface::<IToggleProvider>().into()),
            _ => absent(),
        }
    }

    fn GetPropertyValue(&self, property: UIA_PROPERTY_ID) -> Result<VARIANT> {
        let tree = self.0.tree.lock();
        let node = tree.node(self.1)?;
        let focused = tree.focus() == Some(self.1);
        drop(tree);
        Ok(match property {
            UIA_NamePropertyId => node.name.into(),
            UIA_ControlTypePropertyId => match node.role {
                Button => UIA_ButtonControlTypeId,
                Link { .. } => UIA_HyperlinkControlTypeId,
                Toggle { .. } => UIA_CheckBoxControlTypeId,
            }
            .0
            .into(),
            UIA_IsKeyboardFocusablePropertyId
            | UIA_IsContentElementPropertyId
            | UIA_IsControlElementPropertyId => true.into(),
            UIA_IsEnabledPropertyId => (node.enabled && self.0.enabled()).into(),
            UIA_HasKeyboardFocusPropertyId => focused.into(),
            // SAFETY: read-only query for a previously validated node's host.
            UIA_IsOffscreenPropertyId => unsafe { IsIconic(self.0.hwnd()) }.as_bool().into(),
            UIA_ItemStatusPropertyId if node.role == (Link { current: true }) => "Current page".into(),
            UIA_ToggleToggleStatePropertyId if matches!(node.role, Toggle { .. }) => {
                self.ToggleState()?.0.into()
            }
            _ => VARIANT::default(),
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
        self.0.request(self.1, false)
    }

    fn FragmentRoot(&self) -> Result<IRawElementProviderFragmentRoot> {
        self.node()?;
        root(&self.0).cast()
    }
}

impl IInvokeProvider_Impl for Child_Impl {
    fn Invoke(&self) -> Result<()> {
        if matches!(self.node()?.role, Toggle { .. }) {
            return Err(unavailable());
        }
        self.0.request(self.1, true)
    }
}

impl IToggleProvider_Impl for Child_Impl {
    fn Toggle(&self) -> Result<()> {
        self.ToggleState()?;
        self.0.request(self.1, true)
    }

    fn ToggleState(&self) -> Result<ToggleState> {
        match self.node()?.role {
            Toggle { on: true } => Ok(ToggleState_On),
            Toggle { on: false } => Ok(ToggleState_Off),
            _ => Err(unavailable()),
        }
    }
}
