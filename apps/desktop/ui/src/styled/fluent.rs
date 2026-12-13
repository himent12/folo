// Adapted from GPUI (Apache-2.0): crates/gpui/src/util.rs (FluentBuilder)
//! `FluentBuilder`: conditional steps in a builder chain.

/// Conditional and mapped steps for builder chains (`map`, `when`, `when_some`, …).
pub trait FluentBuilder {
    /// Passes `self` through `f`.
    fn map<U>(self, f: impl FnOnce(Self) -> U) -> U
    where
        Self: Sized,
    {
        f(self)
    }

    /// Applies `then` when `condition` holds.
    fn when(self, condition: bool, then: impl FnOnce(Self) -> Self) -> Self
    where
        Self: Sized,
    {
        if condition { then(self) } else { self }
    }

    /// Applies `then` when `condition` holds, else `else_fn`.
    fn when_else(
        self,
        condition: bool,
        then: impl FnOnce(Self) -> Self,
        else_fn: impl FnOnce(Self) -> Self,
    ) -> Self
    where
        Self: Sized,
    {
        if condition { then(self) } else { else_fn(self) }
    }

    /// Applies `then` with the value when `option` is `Some`.
    fn when_some<T>(self, option: Option<T>, then: impl FnOnce(Self, T) -> Self) -> Self
    where
        Self: Sized,
    {
        if let Some(value) = option { then(self, value) } else { self }
    }

    /// Applies `then` when `option` is `None`.
    fn when_none<T>(self, option: &Option<T>, then: impl FnOnce(Self) -> Self) -> Self
    where
        Self: Sized,
    {
        if option.is_some() { self } else { then(self) }
    }
}
