// Modified by Longbridge for gpui-fast.
//! Clicking GPUI's view gives it the keyboard back.
//!
//! AppKit moves first responder on a press only to a view whose
//! `acceptsFirstResponder` is `YES`, and `NSView` answers `NO`. Upstream makes
//! its view first responder once, when the window opens, so a view the app
//! adds itself (a `WKWebView` added as a subview, say) keeps the keyboard once
//! it has it, however often GPUI's content is clicked. Views attached through
//! `native_views` are unaffected: `may_take_input` still refuses a press that
//! leaves GPUI's focus on one of them.

use objc2::{
    runtime::{AnyObject, Bool, ClassBuilder, Sel},
    sel,
};

pub(crate) fn add_view_methods(decl: &mut ClassBuilder) {
    // SAFETY: The function signature matches the selector's.
    unsafe {
        decl.add_method(
            sel!(acceptsFirstResponder),
            accepts_first_responder as extern "C" fn(_, Sel) -> Bool,
        );
    }
}

extern "C" fn accepts_first_responder(_: &AnyObject, _: Sel) -> Bool {
    Bool::YES
}
