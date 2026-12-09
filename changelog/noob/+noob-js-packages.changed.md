The JS code moved from `js/` into three npm workspace packages in `packages/`:
`@noob-js/core`, `@noob-js/runner` and `@noob-js/gui`.
JS commands now run from the repo root, e.g. `npm run lint` or `npm run build:docs -w @noob-js/gui`.
