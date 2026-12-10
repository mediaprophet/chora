//! Core DOM, Events, Window, Observers, Web builtins, and HostMessaging bindings (`Worker 9B`).

pub mod common;
pub mod dom_tree;
pub mod event_target;
pub mod host_messaging;
pub mod observers;
pub mod shadow_range;
pub mod web_builtins;
pub mod window;

use std::rc::Rc;

use crate::bridge::TemplateRegistry;

/// Installs all Core DOM, Events, Shadow/Range, Window, Observers, Builtins, and HostMessaging
/// templates and globals into the current V8 `Context`.
pub fn install_all(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    // 0. Keep seed template registered for ATP-9-0 smoke compatibility.
    let seed_tmpl = crate::core_webidl::install_core_dom_seed_template(scope);
    reg.register(scope, "CoreDomSeed", seed_tmpl);

    // 1. Register all FunctionTemplates before calling `.inherit(...)` or `.get_function(...)`.
    event_target::register_templates(scope, reg);
    dom_tree::register_templates(scope, reg);
    shadow_range::register_templates(scope, reg);
    window::register_templates(scope, reg);
    observers::register_templates(scope, reg);
    web_builtins::register_templates(scope, reg);
    host_messaging::register_templates(scope, reg);

    // 2. Wire prototype inheritance chains (`CustomEvent -> Event`, `Node -> EventTarget`, etc.).
    event_target::wire_inheritance(scope, reg);
    dom_tree::wire_inheritance(scope, reg);
    shadow_range::wire_inheritance(scope, reg);
    window::wire_inheritance(scope, reg);

    // Clone registry snapshot into an Isolate slot so constructors/factories can instantiate
    // templates directly (`AbortController`, `Document`, `DOMImplementation`, `Observers`, etc.).
    let reg_snapshot = clone_registry_snapshot(scope, reg);
    scope.set_slot(event_target::TemplateRegistryWrapper(Rc::new(reg_snapshot)));

    // 3. Install constructors, `window`/`self`/`document`/`navigator`/`location`/`history`/etc.
    event_target::install_globals(scope, global, reg);
    dom_tree::install_globals(scope, global, reg);
    shadow_range::install_globals(scope, global, reg);
    window::install_globals(scope, global, reg);
    observers::install_globals(scope, global, reg);
    web_builtins::install_globals(scope, global, reg);
    host_messaging::install_globals(scope, global, reg);
}

fn clone_registry_snapshot(
    scope: &mut v8::PinScope<'_, '_>,
    reg: &TemplateRegistry,
) -> TemplateRegistry {
    let mut copy = TemplateRegistry::new();
    let names: Vec<&'static str> = reg.names().collect();
    for name in names {
        if let Some(t) = reg.get(scope, name) {
            copy.register(scope, name, t);
        }
    }
    copy
}
