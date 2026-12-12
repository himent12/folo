// Adapted from GPUI (Apache-2.0): crates/gpui/src/shared_string.rs
//! `SharedString`: an immutable string that clones cheaply (a `&'static str` or an `Arc<str>`).

use std::borrow::{Borrow, Cow};
use std::cmp::Ordering;
use std::fmt::{self, Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::Arc;

/// An immutable string that can be cheaply cloned: a `&'static str` or an `Arc<str>`.
#[derive(Clone)]
pub struct SharedString(Repr);

#[derive(Clone)]
enum Repr {
    Static(&'static str),
    Owned(Arc<str>),
}

impl SharedString {
    /// Creates a static `SharedString` from a `&'static str`.
    pub const fn new_static(str: &'static str) -> Self {
        Self(Repr::Static(str))
    }
    /// Creates a `SharedString` from anything that can become an `Arc<str>`.
    pub fn new(str: impl Into<Arc<str>>) -> Self {
        Self(Repr::Owned(str.into()))
    }
    /// The literal, if any. Owned strings may contain application data.
    pub fn as_static(&self) -> Option<&'static str> {
        match self.0 {
            Repr::Static(s) => Some(s),
            Repr::Owned(_) => None,
        }
    }
    /// The string.
    pub fn as_str(&self) -> &str {
        match &self.0 {
            Repr::Static(s) => s,
            Repr::Owned(s) => s,
        }
    }
}

impl Deref for SharedString {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl Default for SharedString {
    fn default() -> Self {
        Self::new_static("")
    }
}
impl AsRef<str> for SharedString {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}
impl Borrow<str> for SharedString {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}
impl PartialEq for SharedString {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}
impl Eq for SharedString {}
impl PartialOrd for SharedString {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SharedString {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}
impl Hash for SharedString {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}
impl Debug for SharedString {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(self.as_str(), f)
    }
}
impl Display for SharedString {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

macro_rules! impl_str_eq {
    ($( $lhs:ty = $rhs:ty : |$a:ident, $b:ident| $eq:expr ),* $(,)?) => {$(
        impl PartialEq<$rhs> for $lhs {
            fn eq(&self, other: &$rhs) -> bool { let ($a, $b) = (self, other); $eq }
        }
    )*};
}
impl_str_eq! {
    SharedString = String : |a, b| a.as_str() == b,
    String = SharedString : |a, b| a == b.as_str(),
    SharedString = str : |a, b| a.as_str() == b,
    SharedString = &str : |a, b| a.as_str() == *b,
}

macro_rules! impl_from_shared {
    ($( $t:ty => |$v:ident| $body:expr ),* $(,)?) => {$(
        impl From<$t> for SharedString {
            fn from($v: $t) -> Self { $body }
        }
    )*};
}
impl_from_shared! {
    &SharedString => |v| v.clone(),
    &'static str => |v| Self(Repr::Static(v)),
    String => |v| Self(Repr::Owned(v.into())),
    &String => |v| Self(Repr::Owned(v.as_str().into())),
    Arc<str> => |v| Self(Repr::Owned(v)),
    &Arc<str> => |v| Self(Repr::Owned(v.clone())),
    Cow<'static, str> => |v| match v {
        Cow::Borrowed(s) => Self(Repr::Static(s)),
        Cow::Owned(s) => s.into(),
    },
}

impl From<SharedString> for Arc<str> {
    fn from(val: SharedString) -> Self {
        match val.0 {
            Repr::Static(s) => Arc::from(s),
            Repr::Owned(s) => s,
        }
    }
}
impl From<SharedString> for String {
    fn from(val: SharedString) -> Self {
        val.as_str().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_whatever_the_storage() {
        let a = SharedString::new_static("abc");
        let b = SharedString::from(String::from("abc"));
        assert_eq!(a, b);
        assert_eq!(a, "abc");
        assert_eq!((&*b, String::from(b.clone())), ("abc", String::from("abc")));
        assert!(SharedString::default().is_empty());
    }
}
