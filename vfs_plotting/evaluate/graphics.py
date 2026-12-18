"""Headless figures and a local HTML index. All scientific reductions precede map rendering."""

from html import escape

import matplotlib

matplotlib.use("Agg")
import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from scipy.spatial import cKDTree

from .fields import LAT, div


def lines(ax, frame, fields, title, unit):
    for key, label in fields.items():
        if key in frame:
            ax.plot(frame.day, frame[key], lw=1.2, label=label)
    ax.set(title=title, xlabel="Model day", ylabel=unit)
    if ax.lines:
        ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.22)


def xyz(lon, lat):
    x, y = np.broadcast_arrays(np.deg2rad(lon), np.deg2rad(lat))
    return np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], axis=-1)


def period(ds, name):
    weight = ds[name + "_valid_days"].values
    return div(np.nansum(ds[name].values * weight, axis=0), weight.sum(0))


def plots(dest, info, df, metrics, monthly):
    figures = []

    def save(fig, name, title):
        fig.suptitle(title, fontsize=16, weight="bold")
        fig.savefig(dest / (name + ".png"), dpi=145, bbox_inches="tight")
        plt.close(fig)
        figures.append((name, title))

    if len(df):
        fig, ax = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
        panels = [
            (
                {"numerical_energy_residual_J_m2": "Numerical", "upstream_residual_J_m2": "Upstream"},
                "Cumulative energy residual",
                "J m⁻²",
            ),
            (
                {"numerical_rate_W_m2": "Numerical", "upstream_rate_W_m2": "Upstream"},
                "Energy residual by interval",
                "W m⁻²",
            ),
            ({"water_residual_kg_m2": "Water"}, "Water inventory residual", "kg m⁻²"),
            ({"salt_relative": "Salt"}, "Salt inventory residual", "fraction of initial salt"),
            ({"max_air_speed_m_s": "Atmosphere"}, "Peak native edge wind", "m s⁻¹"),
            (
                {"max_ocean_speed_m_s": "Ocean", "max_ice_speed_m_s": "Ice"},
                "Peak ocean and ice edge speeds",
                "m s⁻¹",
            ),
        ]
        for a, (fields, title, unit) in zip(ax.flat, panels):
            lines(a, df, fields, title, unit)
            for t in info["restarts"]:
                a.axvline(t, color="0.5", alpha=0.32, lw=0.7)
        save(fig, "budgets", "Coupled budgets and extremes")
    if len(metrics):
        fig, ax = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
        for a, key, title, unit in zip(
            ax.flat,
            [
                "ice_extent_km2",
                "ice_volume_km3",
                "60_sst_C",
                "60_upper50_heat_J_m2",
                "60_near_freezing_fraction",
                "70_lid_temperature_K",
            ],
            [
                "Sea-ice extent at 15% concentration",
                "Sea-ice volume",
                "Ocean SST poleward of 60°",
                "Upper 50 m heat content poleward of 60°",
                "Ocean area within 0.25°C of freezing",
                "Model lid poleward of 70°",
            ],
            ["km²", "km³", "°C", "J m⁻²", "fraction", "K"],
        ):
            lines(a, metrics, {"north_" + key: "North", "south_" + key: "South"}, title, unit)
        save(fig, "polar-series", "Polar ice, ocean and atmosphere")
        fig, ax = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
        for a, key, title, unit in zip(
            ax.flat[:3],
            ["d20_m", "sst_C", "lowlevel_u_m_s"],
            [
                "Depth of the 20°C isotherm",
                "Sea surface temperature",
                "Lowest atmospheric eastward wind",
            ],
            ["m", "°C", "m s⁻¹"],
        ):
            lines(
                a, metrics, {"pacific_west_" + key: "West", "pacific_east_" + key: "East"}, title, unit
            )
        with xr.open_dataset(dest / "sections.nc", decode_times=False) as s:
            last = s.isel(time=-1)
            im = ax.flat[3].pcolormesh(
                s.pacific_lon, s.depth_m, last.pacific_temperature.T, shading="auto", cmap="RdYlBu_r"
            )
            ax.flat[3].invert_yaxis()
            ax.flat[3].set(
                title=f"Equatorial temperature at day {metrics.day.iloc[-1]:g}",
                xlabel="Longitude (°E)",
                ylabel="Depth (m)",
            )
            fig.colorbar(im, ax=ax.flat[3], label="°C")
            save(fig, "pacific", "Equatorial Pacific evolution, 5°S–5°N")
            peak = int(metrics.air_peak_m_s.to_numpy().argmax())
            day = metrics.day.iloc[peak]
            row = s.isel(time=peak)
            fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
            im = ax[0, 0].pcolormesh(
                s.lat_band, s.pressure_hpa, row.air_temperature.T, shading="auto", cmap="RdYlBu_r"
            )
            w = row.eastward_wind.values.T
            finite = w[np.isfinite(w)]
            levels = np.arange(-200.0, 221.0, 20.0)
            if len(finite):
                levels = levels[(levels > finite.min()) & (levels < finite.max())]
                if len(levels):
                    cs = ax[0, 0].contour(
                        s.lat_band, s.pressure_hpa, w, levels=levels, colors=".2", linewidths=0.7
                    )
                    ax[0, 0].clabel(cs, fmt="%g", fontsize=7)
            ax[0, 0].set(
                yscale="log",
                ylim=(1000, 1),
                ylabel="Pressure (hPa)",
                xlabel="Latitude (°N)",
                title=f"Day {day:g} · temperature and eastward wind",
            )
            fig.colorbar(im, ax=ax[0, 0], label="K")
            ax[0, 1].plot(row.peak_wind_profile, row.peak_pressure_profile, ".-", ms=3)
            ax[0, 1].set(
                yscale="log",
                ylim=(1000, 1),
                xlabel="Signed native velocity (m s⁻¹)",
                ylabel="Pressure (hPa)",
                title=f"Day {day:g} · fastest edge {int(metrics.air_peak_edge.iloc[peak])}",
            )
            lines(
                ax[1, 0],
                metrics,
                {
                    "max_adjacent_wind_jump_m_s": "All interfaces",
                    "p999_wind_jump_m_s": "99.9th percentile",
                    "max_reversing_jump_m_s": "Sign-changing interfaces",
                },
                "Largest adjacent-layer wind jump",
                "m s⁻¹",
            )
            lines(
                ax[1, 1],
                metrics,
                {"alternating_triples_over_20_m_s": "Three consecutive levels"},
                "Alternating signs with all |u| > 20 m/s",
                "edge–level triples",
            )
            save(fig, "atmosphere", "Upper-level winds and vertical structure")
        if "soil_water_kg_m2" in metrics:
            fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
            for a, key, title, unit in zip(
                ax.flat[:3],
                ["soil_water_kg_m2", "land_snow_kg_m2", "land_skin_K"],
                ["Soil water inventory", "Snow inventory", "Skin temperature"],
                ["kg m⁻² land", "kg m⁻² land", "K"],
            ):
                lines(a, metrics, {key: "Land-area mean"}, title, unit)
            lines(
                ax.flat[3],
                df,
                {"land_water_kg_m2_global": "Land storage", "runoff_kg_m2": "Cumulative runoff"},
                "Campaign global-area ledger",
                "kg m⁻² global",
            )
            save(fig, "land", "Continental water and temperature")
    if not monthly.data_vars:
        return figures
    ds = monthly
    if "air_temperature" in ds:
        from ..climate_plots import plot_section

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        summary = xr.Dataset(
            {
                "temperature": (("lat", "pressure_hpa"), period(ds, "air_temperature")),
                "zonal_wind": (("lat", "pressure_hpa"), period(ds, "eastward_wind")),
            },
            coords={"lat": ds.lat_band.values, "pressure_hpa": ds.pressure_hpa.values},
        )
        plot_section(summary, ax=ax[0])
        ax[0].set_title("Temperature and eastward wind")
        im = ax[1].pcolormesh(
            ds.pacific_lon,
            ds.depth_m,
            period(ds, "pacific_temperature").T,
            shading="auto",
            cmap="RdYlBu_r",
        )
        ax[1].invert_yaxis()
        ax[1].set(title="Equatorial Pacific temperature", xlabel="Longitude (°E)", ylabel="Depth (m)")
        fig.colorbar(im, ax=ax[1], label="°C")
        save(fig, "mean-sections", "Covered-period mean atmospheric and ocean sections")
    tree = cKDTree(xyz(ds.longitude, ds.latitude))
    lon = np.arange(-179.5, 180)
    lat = np.arange(-89.5, 90)
    ids = tree.query(xyz(lon[None, :], lat[:, None]))[1]

    def native_map(fig, ax, val, title, cmap, units, mask_ocean=False):
        val = np.where(ds.land_mask == 0, val, np.nan) if mask_ocean else val
        ax.set_facecolor("#ccd2ce")
        limit = None
        if cmap == "RdBu_r" and np.isfinite(val).any():
            limit = np.nanmax(abs(val)) or 1.0
        im = ax.imshow(
            val[ids],
            extent=(-180, 180, -90, 90),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
            vmin=-limit if limit else None,
            vmax=limit,
        )
        ax.set(title=title, xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        fig.colorbar(im, ax=ax, shrink=0.83, label=units)

    if "max_ocean_edge" in df and "edge_latitude" in ds:
        counted = df.loc[(df.day > 0) & df.max_ocean_edge.notna()].copy()
        if len(counted):
            counted["edge"] = counted.max_ocean_edge.astype(int)
            edges = (
                counted.groupby("edge")
                .agg(
                    records=("edge", "size"),
                    peak_m_s=("max_ocean_speed_m_s", "max"),
                    median_level=("max_ocean_level", "median"),
                )
                .reset_index()
            )
            edges["latitude"] = ds.edge_latitude.values[edges.edge]
            edges["longitude"] = ds.edge_longitude.values[edges.edge]
            edges.sort_values("records", ascending=False).to_csv(
                dest / "ocean_hotspots.csv", index=False
            )
            fig, ax = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
            ax[0].imshow(
                ds.land_mask.values[ids],
                extent=(-180, 180, -90, 90),
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap=matplotlib.colors.ListedColormap(["#e8f2f5", "#c8d0c9"]),
                vmin=0,
                vmax=1,
            )
            im = ax[0].scatter(
                edges.longitude,
                edges.latitude,
                s=12 + 240 * edges.records / edges.records.max(),
                c=edges.median_level,
                cmap="plasma",
                edgecolors="white",
                linewidths=0.4,
            )
            fig.colorbar(im, ax=ax[0], label="Median winning level (0 = surface)")
            ax[0].set(
                title="Marker area increases with frequency",
                xlabel="Longitude (°E)",
                ylabel="Latitude (°N)",
            )
            ax[1].scatter(
                counted.day,
                counted.max_ocean_speed_m_s,
                c=counted.max_ocean_level,
                cmap="plasma",
                norm=im.norm,
                s=8,
            )
            ax[1].set(
                xlabel="Model day",
                ylabel="m s⁻¹",
                title="Peak ocean edge speed, colored by vertical level",
            )
            save(fig, "ocean-hotspots", "Locations of the fastest ocean currents at diagnostic times")
    fields = []
    sst = "sst" if "sst" in ds else "snapshot_sst"
    if sst in ds:
        temp = period(ds, sst)
        ocean = (ds.land_mask.values == 0) & np.isfinite(temp)
        fields.append((temp, "Sea surface temperature", "RdYlBu_r", "°C", True))
        if ocean.any():
            anomaly = temp - np.average(temp[ocean], weights=ds.cell_area.values[ocean])
            fields.append((anomaly, "SST minus wet-area global mean", "RdBu_r", "°C", True))
    if "upper100_u" in ds:
        u, v = (period(ds, k) for k in ["upper100_u", "upper100_v"])
        fields.append((np.hypot(u, v), "Upper 100 m mean circulation", "viridis", "m s⁻¹", True))
    if "soil_water_kg_m2" in ds:
        fields.append(
            (period(ds, "soil_water_kg_m2"), "Soil water inventory", "YlGnBu", "kg m⁻²", False)
        )
    if fields:
        fig, ax = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained")
        for a, (val, title, cmap, unit, mask) in zip(ax.flat, fields):
            native_map(fig, a, val, title, cmap, unit, mask)
            if title.startswith("Upper"):
                # Regular plotting stencil, nearest native cell, original east/north components.
                lonq = lon[::10]
                latq = lat[::9]
                iq = ids[::9, ::10]
                q = a.quiver(
                    lonq,
                    latq,
                    u[iq],
                    v[iq],
                    scale_units="width",
                    scale=14,
                    width=0.0022,
                    color="#eeb94a",
                )
                a.quiverkey(q, 0.82, 0.07, 1.0, "1 m/s", coordinates="axes", labelcolor="white")
        for a in list(ax.flat)[len(fields) :]:
            a.set_visible(False)
        save(fig, "surface", "Covered-period mean surface fields and upper-ocean flow")
    hydro = [k for k in ["precipitation", "evaporation", "p_minus_e"] if k in ds]
    if hydro:
        fig, ax = plt.subplots(
            len(hydro), 2, figsize=(13, 3.1 * len(hydro)), layout="constrained", squeeze=False
        )
        bands = np.clip(((ds.latitude.values + 90) // 5).astype(int), 0, len(LAT) - 1)
        for i, k in enumerate(hydro):
            label = {
                "precipitation": "Precipitation",
                "evaporation": "Evaporation",
                "p_minus_e": "P − E",
            }[k]
            cmap = "RdBu_r" if k == "p_minus_e" else "YlGnBu"
            native_map(fig, ax[i, 0], period(ds, k), label, cmap, "mm/day")
            # Empty months remain blank, including interior gaps in sparse campaigns.
            months = pd_months(ds.month.values)
            zm = np.full((len(months), len(LAT)), np.nan)
            for j, month in enumerate(months):
                if month in ds.month.values:
                    val = ds[k].sel(month=month).values
                    for b in np.unique(bands):
                        m = (bands == b) & np.isfinite(val)
                        if m.any():
                            zm[j, b] = np.average(val[m], weights=ds.cell_area.values[m])
            im = ax[i, 1].imshow(
                zm.T,
                aspect="auto",
                origin="lower",
                extent=(-0.5, len(months) - 0.5, -90, 90),
                cmap=cmap,
                interpolation="nearest",
            )
            ticks = np.unique(np.linspace(0, len(months) - 1, min(6, len(months)), dtype=int))
            ax[i, 1].set(
                xticks=ticks,
                xticklabels=months[ticks],
                ylabel="Latitude (°N)",
                title=label + " by month",
            )
            fig.colorbar(im, ax=ax[i, 1], label="mm/day", shrink=0.83)
        save(fig, "water-cycle", "Surface water cycle · " + info["surface_source"])
    if "ice_concentration" in ds:
        candidates = ds.month.values[ds.snapshot_coverage_days.values > 0]
        # Include the month of least southern ice volume as well as the endpoints.
        columns = [candidates[0], candidates[-1]]
        if len(metrics) and "south_ice_volume_km3" in metrics:
            import cftime

            when = cftime.num2date(
                metrics.loc[metrics.south_ice_volume_km3.idxmin(), "day"] * 86400,
                ds.attrs["clock_units"],
                ds.attrs["calendar"],
            )
            key = f"{when.year:04d}-{when.month:02d}"
            if key in candidates:
                columns.append(key)
        columns = sorted(set(columns))
        fig, ax = plt.subplots(
            2,
            len(columns),
            figsize=(5.1 * len(columns), 8),
            subplot_kw={"projection": "polar"},
            squeeze=False,
            layout="constrained",
        )
        th = np.linspace(-np.pi, np.pi, 241)
        ra = np.linspace(0, 40, 81)
        lng, rr = np.meshgrid((th[1:] + th[:-1]) / 2, (ra[1:] + ra[:-1]) / 2)
        for i, sign in enumerate([-1, 1]):
            ii = tree.query(xyz(np.rad2deg(lng), sign * (90 - rr)))[1]
            for j, m in enumerate(columns):
                a = ax[i, j]
                val = ds.ice_concentration.sel(month=m).values
                a.grid(False)
                a.set_theta_zero_location("N")
                a.set_theta_direction(-sign)
                im = a.pcolormesh(
                    th,
                    ra,
                    np.where(ds.land_mask.values[ii] == 0, val[ii], np.nan),
                    shading="flat",
                    cmap="Blues",
                    vmin=0,
                    vmax=1,
                )
                a.set_facecolor("#bbc4be")
                a.set_rticks([10, 20, 30])
                a.set_yticklabels([])
                a.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2], ["0°", "90°E", "180°", "90°W"])
                a.set_title(
                    ("Antarctic" if sign < 0 else "Arctic") + " · " + str(m), loc="center", pad=12
                )
        fig.colorbar(im, ax=list(ax.flat), label="Ice concentration", shrink=0.72)
        save(fig, "polar-maps", "Monthly sea-ice concentration at the endpoints and southern minimum")
    return figures


def pd_months(months):
    """Month labels including unsampled months, independent of Gregorian day counts."""
    start, end = months[0], months[-1]
    return np.arange(np.datetime64(start, "M"), np.datetime64(end, "M") + 1).astype(str)


def report(dest, info, df, metrics, events, monthly, figures):
    label = escape(info["run"])
    parts = [
        f"<h1>{label}</h1>",
        (
            f"<p>Model days {info['start_day']:g}–{info['end_day']:g}. "
            f"{len(df):,} diagnostic records, {len(metrics):,} snapshots and {info['surface_intervals']:,} surface intervals.</p>"
        ),
    ]
    if len(df) > 1 and "numerical_energy_residual_J_m2" in df:
        rate = df.numerical_energy_residual_J_m2.diff().iloc[1:]
        elapsed = df.seconds.iloc[-1] - df.seconds.iloc[0]
        parts.append(
            f"<p>Mean numerical energy residual <b>{rate.sum() / elapsed:+.4g} W m⁻²</b>. "
            f"Mean absolute interval residual <b>{rate.abs().sum() / elapsed:.4g} W m⁻²</b>.</p>"
        )
    parts.append(
        "<p>Surface flux source: " + escape(info["surface_source"]) + ". "
        "Monthly means cover the sampled durations below. Snapshot fluxes represent only the last coupling interval.</p>"
    )
    if len(events):
        parts.extend(
            [
                "<h2>Diagnostic extremes</h2>",
                events.to_html(index=False, na_rep="—", float_format=lambda x: f"{x:.6g}"),
            ]
        )
    if monthly.data_vars:
        coverage = monthly[["snapshot_coverage_days", "surface_coverage_days"]].to_dataframe()
        parts.extend(
            [
                "<h2>Days of coverage by calendar month</h2>",
                coverage.to_html(float_format=lambda x: f"{x:.3f}"),
            ]
        )
    for name, title in figures:
        parts.append(
            f'<h2>{escape(title)}</h2><a href="{name}.png"><img loading="lazy" src="{name}.png" alt="{escape(title)}"></a>'
        )
    files = sorted(p.name for p in dest.iterdir() if p.suffix in {".csv", ".nc", ".json"})
    parts.append(
        "<h2>Analysis data</h2><ul>"
        + "".join(f'<li><a href="{s}">{s}</a></li>' for s in files)
        + "</ul>"
    )
    (dest / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>'
        + label
        + '</title><meta name="viewport" content="width=device-width, initial-scale=1"><style>'
        "body{font:16px/1.55 system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#193447}"
        "img{width:100%;height:auto}table{display:block;overflow-x:auto;border-collapse:collapse}td,th{padding:.3rem .55rem;border:1px solid #cbd3d4}"
        "</style><main>" + "".join(parts) + "</main></html>",
        encoding="utf-8",
    )
