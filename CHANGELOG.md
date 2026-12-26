# Changelog

## Unreleased

- The live page is easier to read and to use: darker links, areas that scroll with the keyboard. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: one missing plot in a past trial gave a nonsense error variance (about minus thirteen million) without a warning. `pooled_variances` now handles missing plots, and `mask` refuses missing and infinite values.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
