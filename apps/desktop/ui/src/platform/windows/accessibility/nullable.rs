//! UIA returns S_OK and a null interface when e.g. a sibling does not exist.
//! windows-rs projects these methods as Result<T> where T must be non-null.
//! Returning Error::empty() gives S_OK, but the generated thunk only writes
//! its output on Ok(T). Initialize that slot at the ABI boundary, before
//! invoking the original thunk. Callers may supply uninitialized storage.

use ::windows::{
    Win32::{Foundation::E_POINTER, UI::Accessibility::*},
    core::{GUID, HRESULT, Interface},
};
use std::{ffi::c_void, ptr};

// Use the SDK's own table, IIDs, reference counting and identity offsets. Only
// the listed nullable outputs need a preamble. Other slots stay as generated.
macro_rules! provider {
    ($name:ident, $table:ident, $interface:ident, $vtable:ident, $implementation:ident,
     $($method:ident($($arg:ident: $ty:ty),*)),+ $(,)?) => {
        #[repr(transparent)]
        #[derive(Clone)]
        pub(super) struct $name(pub(super) $interface);

        #[repr(transparent)]
        pub(super) struct $table($vtable);

        // SAFETY: Both wrappers are transparent over the original interface
        // and its exact vtable. The replacements have identical signatures.
        unsafe impl Interface for $name {
            type Vtable = $table;
            const IID: GUID = $interface::IID;
        }

        impl windows_core::RuntimeName for $name {
            const NAME: &'static str = <$interface as windows_core::RuntimeName>::NAME;
        }

        impl $table {
            pub(super) fn matches(iid: &GUID) -> bool {
                $vtable::matches(iid)
            }

            pub(super) const fn new<I: $implementation, const OFFSET: isize>() -> Self {
                let mut table = $vtable::new::<I, OFFSET>();
                $(table.$method = {
                    unsafe extern "system" fn initialize<I: $implementation, const OFFSET: isize>(
                        this: *mut c_void, $($arg: $ty,)* out: *mut *mut c_void,
                    ) -> HRESULT {
                        if out.is_null() {
                            return E_POINTER;
                        }
                        // SAFETY: COM provides a writable output slot. Forward this
                        // and all arguments to the original entry for this identity.
                        unsafe {
                            out.write(ptr::null_mut());
                            ($vtable::new::<I, OFFSET>().$method)(this, $($arg,)* out)
                        }
                    }
                    initialize::<I, OFFSET>
                };)+
                Self(table)
            }
        }
    };
}

provider!(
    Simple,
    SimpleTable,
    IRawElementProviderSimple,
    IRawElementProviderSimple_Vtbl,
    IRawElementProviderSimple_Impl,
    GetPatternProvider(pattern: UIA_PATTERN_ID),
    HostRawElementProvider(),
);
provider!(
    Fragment,
    FragmentTable,
    IRawElementProviderFragment,
    IRawElementProviderFragment_Vtbl,
    IRawElementProviderFragment_Impl,
    Navigate(direction: NavigateDirection),
);
provider!(
    FragmentRoot,
    FragmentRootTable,
    IRawElementProviderFragmentRoot,
    IRawElementProviderFragmentRoot_Vtbl,
    IRawElementProviderFragmentRoot_Impl,
    GetFocus(),
);
