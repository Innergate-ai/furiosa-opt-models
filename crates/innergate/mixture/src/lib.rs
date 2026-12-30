//! Models as trees of `Module`s: numerical operations, reusable module structures and sized model
//! definitions.

#![feature(register_tool)]
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(inherent_associated_types)]
#![feature(associated_type_defaults)]
#![feature(adt_const_params, unsized_const_params)]
#![feature(const_trait_impl, const_type_name)]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

extern crate self as furiosa_opt_mixture;

mod module;
pub use module::Module;

/// Implements the common traits of a `PhantomData` marker for every parameter, where a derive
/// would bound each parameter by the trait.
macro_rules! marker {
    ([$($param:tt)*] $marker:ty) => {
        impl<$($param)*> Clone for $marker {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<$($param)*> Copy for $marker {}

        impl<$($param)*> ::core::fmt::Debug for $marker {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(::core::any::type_name::<Self>())
            }
        }

        impl<$($param)*> Default for $marker {
            fn default() -> Self {
                Self(::core::marker::PhantomData)
            }
        }

        impl<$($param)*> PartialEq for $marker {
            fn eq(&self, _: &Self) -> bool {
                true
            }
        }

        impl<$($param)*> Eq for $marker {}
    };
}

pub mod models;
#[doc(hidden)]
pub mod ops;
pub mod tensor;
