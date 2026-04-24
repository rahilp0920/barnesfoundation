#!/usr/bin/env python3
"""
Modern, non-technical mapping prototype for Philadelphia school + Barnes data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

try:
    import pgeocode
except ImportError:
    pgeocode = None


DATA_FILE = Path("barnes_schools_joined.csv")
OSP_FILE = Path("office_strategic_partnerships.csv")


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _first_non_empty(series: pd.Series) -> str | None:
    for value in series:
        if pd.notna(value) and str(value).strip():
            return str(value)
    return None


def _geocode_zip_codes(zip_codes: pd.Series) -> pd.DataFrame:
    if pgeocode is None:
        return pd.DataFrame({"latitude": pd.NA, "longitude": pd.NA}, index=zip_codes.index)

    nomi = pgeocode.Nominatim("us")
    cleaned = zip_codes.astype(str).str.extract(r"(\d{5})", expand=False)
    unique_zips = sorted({z for z in cleaned.dropna().tolist() if z.strip()})

    zip_to_coords: dict[str, tuple[float | None, float | None]] = {}
    for zip_code in unique_zips:
        row = nomi.query_postal_code(zip_code)
        lat = row.get("latitude")
        lon = row.get("longitude")
        if pd.notna(lat) and pd.notna(lon):
            zip_to_coords[zip_code] = (float(lat), float(lon))
        else:
            zip_to_coords[zip_code] = (None, None)

    latitudes = cleaned.map(lambda z: zip_to_coords.get(z, (None, None))[0] if pd.notna(z) else None)
    longitudes = cleaned.map(lambda z: zip_to_coords.get(z, (None, None))[1] if pd.notna(z) else None)

    return pd.DataFrame({"latitude": latitudes, "longitude": longitudes}, index=zip_codes.index)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing required file: {DATA_FILE}")

    raw = pd.read_csv(DATA_FILE, dtype=str)

    # Build school-level records so non-technical users get one row per school.
    grouped = (
        raw.groupby("school_name", dropna=False)
        .agg(
            organization_name=("OrganizationName", _first_non_empty),
            zip_code=("OrganizationZipCode", _first_non_empty),
            school_district=("School District", _first_non_empty),
            econ_disadvantaged=("pct_economically_disadvantaged", "first"),
            student_attendance=("student_attendance_2324", "first"),
            barnes_tickets=("Quantity", lambda s: _to_numeric(s).sum(min_count=1)),
            barnes_visits=("OrderNumber", "nunique"),
            event_types=("EventName", lambda s: ", ".join(sorted({x for x in s.dropna() if str(x).strip()}))),
        )
        .reset_index()
    )

    grouped["school_label"] = grouped["school_name"].fillna(grouped["organization_name"])
    grouped["econ_disadvantaged"] = _to_numeric(grouped["econ_disadvantaged"])
    grouped["student_attendance"] = _to_numeric(grouped["student_attendance"])
    grouped["barnes_tickets"] = _to_numeric(grouped["barnes_tickets"]).fillna(0)
    grouped["barnes_visits"] = _to_numeric(grouped["barnes_visits"]).fillna(0)
    grouped["zip_code"] = grouped["zip_code"].astype(str).str.extract(r"(\d{5})", expand=False)
    geocoded = _geocode_zip_codes(grouped["zip_code"])
    grouped["latitude"] = geocoded["latitude"]
    grouped["longitude"] = geocoded["longitude"]

    if OSP_FILE.exists():
        osp = pd.read_csv(OSP_FILE, dtype=str)
        join_col = "school_name" if "school_name" in osp.columns else None
        if join_col:
            grouped = grouped.merge(
                osp.drop_duplicates(join_col),
                left_on="school_label",
                right_on=join_col,
                how="left",
                suffixes=("", "_osp"),
            )

    return grouped


def filter_panel(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    districts = sorted([d for d in df["school_district"].dropna().unique() if str(d).strip()])
    selected_districts = st.sidebar.multiselect("District", districts, default=districts)

    econ_vals = df["econ_disadvantaged"].dropna()
    econ_min = float(econ_vals.min()) if not econ_vals.empty else 0.0
    econ_max = float(econ_vals.max()) if not econ_vals.empty else 100.0
    econ_range = st.sidebar.slider(
        "Economically Disadvantaged (%)",
        min_value=float(max(0.0, econ_min)),
        max_value=float(min(100.0, econ_max if econ_max > econ_min else econ_min + 1.0)),
        value=(
            float(max(0.0, econ_min)),
            float(min(100.0, econ_max if econ_max > econ_min else econ_min + 1.0)),
        ),
        step=1.0,
    )

    attendance_vals = df["student_attendance"].dropna()
    att_min = float(attendance_vals.min()) if not attendance_vals.empty else 0.0
    att_max = float(attendance_vals.max()) if not attendance_vals.empty else 100.0
    attendance_range = st.sidebar.slider(
        "Student Attendance Rate (%)",
        min_value=float(max(0.0, att_min)),
        max_value=float(min(100.0, att_max if att_max > att_min else att_min + 1.0)),
        value=(
            float(max(0.0, att_min)),
            float(min(100.0, att_max if att_max > att_min else att_min + 1.0)),
        ),
        step=1.0,
    )

    min_visits = int(
        st.sidebar.number_input(
            "Minimum Barnes Visits",
            min_value=0,
            max_value=int(df["barnes_visits"].max()) if not df["barnes_visits"].isna().all() else 100,
            value=1,
            step=1,
        )
    )

    filtered = df.copy()
    if selected_districts:
        filtered = filtered[filtered["school_district"].isin(selected_districts)]
    filtered = filtered[
        (filtered["econ_disadvantaged"].isna() | filtered["econ_disadvantaged"].between(econ_range[0], econ_range[1], inclusive="both"))
        & (filtered["student_attendance"].isna() | filtered["student_attendance"].between(attendance_range[0], attendance_range[1], inclusive="both"))
        & (filtered["barnes_visits"] >= min_visits)
    ]
    filtered = filtered.dropna(subset=["latitude", "longitude"])

    return filtered


def render_map(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("No schools match the current filters.")
        return

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position="[longitude, latitude]",
        get_radius="barnes_visits * 65",
        get_fill_color="[37, 99, 235, 180]",
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(
        latitude=float(df["latitude"].mean()),
        longitude=float(df["longitude"].mean()),
        zoom=10.0,
        pitch=0,
    )

    tooltip = {
        "html": """
        <b>{school_label}</b><br/>
        District: {school_district}<br/>
        Econ. Disadvantaged: {econ_disadvantaged}%<br/>
        Student Attendance: {student_attendance}%<br/>
        Barnes Visits: {barnes_visits}<br/>
        Barnes Tickets: {barnes_tickets}
        """
    }

    st.pydeck_chart(
        pdk.Deck(
            map_style="mapbox://styles/mapbox/light-v11",
            initial_view_state=view_state,
            layers=[layer],
            tooltip=tooltip,
        ),
        width="stretch",
    )


def main() -> None:
    st.set_page_config(
        page_title="WUDAC School + Barnes Map Prototype",
        page_icon=":round_pushpin:",
        layout="wide",
    )

    st.title("Philadelphia School Opportunity Map")
    st.caption(
        "Prototype combining cleaned school/fiscal data, Barnes visit data, and Office of Strategic Partnerships overlays."
    )

    try:
        df = load_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    filtered = filter_panel(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Schools Visible", f"{len(filtered):,}")
    col2.metric("Total Barnes Visits", f"{int(filtered['barnes_visits'].sum()):,}")
    col3.metric("Total Barnes Tickets", f"{int(filtered['barnes_tickets'].sum()):,}")

    render_map(filtered)

    st.subheader("Filtered School List")
    st.dataframe(
        filtered[
            [
                "school_label",
                "school_district",
                "econ_disadvantaged",
                "student_attendance",
                "barnes_visits",
                "barnes_tickets",
                "event_types",
            ]
        ].rename(
            columns={
                "school_label": "School",
                "school_district": "District",
                "econ_disadvantaged": "Economically Disadvantaged (%)",
                "student_attendance": "Student Attendance Rate (%)",
                "barnes_visits": "Barnes Visits",
                "barnes_tickets": "Barnes Tickets",
                "event_types": "Barnes Event Types",
            }
        ),
        width="stretch",
        hide_index=True,
    )


if __name__ == "__main__":
    main()
