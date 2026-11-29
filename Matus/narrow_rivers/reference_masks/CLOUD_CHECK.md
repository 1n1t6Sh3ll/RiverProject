# VIIRS cloud check, started 2026-11-28

Draw clouds in `<date>/viirs_clouds/viirs_clouds_<date>.shp` over
`patches/nenana_<yyyymmdd>/<date>_viirs_wide_falsecolour.tif` (+ `_thermal`), grid = `viirs_grid_box.geojson`.
A cell counts as cloudy if a polygon covers any part of it. Scene IDs: `scene_ids.csv`.

| date | season | Landsat scene | cloud check | notes |
|---|---|---|---|---|
| 2023-04-19 | pre-breakup (blind test) | LC90690152023109LGN00 | ☑ 2026-11-28 | no clouds, layer stays empty |
| 2023-05-05 | breakup | LC90690152023125LGN00 | ☑ 2026-11-28 | 10 cloud polygons, 290 cells (2.7 % of box), 18 of 1,014 usable lost |
| 2023-07-24 | summer | LC90690152023205LGN00 | ☑ 2026-11-28 | 23 cloud polygons, 1,204 cells (11.4 % of box), 128 of 970 usable lost |
| 2023-10-04 | freeze-up (blind test) | LC80690152023277LGN00 | ☑ 2026-11-28 | no clouds, layer stays empty |
| 2024-04-21 | breakup | LC90690152024112LGN00 | ☑ 2026-11-28 | no clouds, layer stays empty |
| 2024-06-22 | summer | LC90710152024174LGN00 | ☑ 2026-11-28 | no clouds, layer stays empty |
| 2024-09-02 | freeze-up | LC80710152024246LGN00 | ☑ 2026-11-28 | 5 cloud polygons, 407 cells (3.9 % of box), 27 of 1,287 usable lost |
| 2025-07-04 | summer (held out, clouds only) | LC90700152025185LGN00 | ☑ 2026-11-28 | 1 cloud polygon, 10 cells (0.1 % of box) |
| 2026-03-26 | ice | LC90690152026085LGN00 | ☑ 2026-11-28 | no clouds, layer stays empty |
| 2026-08-01 | summer | LC90690152026213LGN00 | ☑ 2026-11-28 | 9 cloud polygons, 170 cells (1.6 % of box), 6 of 1,389 usable lost |

When all are ticked: rerun `make_cloud_layers.py --apply` → select_cells → apply_overrides per date.
