# GT7 target

Start with the entry point for the artifact you need. Source readers and source-specific
classifiers belong in `modkit/frontends`. Target programs, material layouts and final
byte checks live here.

| Task | Start here | Follow into |
| --- | --- | --- |
| Inspect an archived vehicle and its available templates | `vehicle_plan.py`, `runtime_pack.py` | `_models/donor_profiles.py` |
| Compile an exterior or a wheel | `single_vehicle.py`, `mdl4_compiler.py` | `_models/`, `_surfaces/` |
| Change light control, emitters or projected light | `_lighting/source_lights.py`, `_lighting/light_projection.py` | `_lighting/signal_lights.py`, `_lighting/reverse_lights.py`, `_lighting/mdl4_lights.py` |
| Work on a driver, camera or dashboard | `_interior/` | `_models/car5_cameras.py`, `_models/car5_compiler.py` |
| Compile GT4 target resources | `gt4_expansion.py`, `_assembly/gt4_vehicle.py` | `_assembly/static_models.py`, `_surfaces/texture_variants.py` |
| Work on vehicle identity, stock parts, dealer data or audio | `compile_gt7.py`, `_assembly/vehicle_input.py` | `_catalog/` |
| Assemble previews and verify final resources | `batch.py`, `six_car.py`, `preview_merge.py` | `admission.py`, `verify_preview.py`, `_surfaces/surface_audit.py` |

## Import convention

The six underscore directories organize one Python package. Its public module names
stay flat. Use `from modkit.targets.gt7 import signal_lights` or
`from modkit.targets.gt7.signal_lights import verify`. Inside the target, use
`from . import signal_lights`. Importing a private directory as a package can
load a second copy of a module and split its state. The fixed source directories
are listed in `__init__.py`. Keep module basenames unique across them.
`test_unit_vehicle_variants.TargetLayout` checks this from a clean import.

## Adding a source form

1. Preserve the raw input and identify the source draw, material, control or table.
2. Run `python -m modkit.targets.gt7.vehicle_plan --pack PACK IR`. Check both
   quality tiers. A supported body layout and a compatible camera template
   are independent decisions.
3. Add a shared conversion with a positive test and a near miss. Record
   unsupported forms in the report. Keep mesh slots and template IDs out of
   the source classifier.
4. Compare the packed mesh, selector, material, sampler and payload against the
   source evidence. Check unrelated draws after each table or buffer allocation.
5. Run the [source-generation checks](../../../docs/guides/source-generation-parity.md).
   Track in-game observations separately from offline readback.
