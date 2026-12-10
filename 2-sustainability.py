"""Measure the Adult baseline classifier's operational and embodied emissions.

Context
-------
Run this script after ``1-classification.ipynb`` has saved the fitted classifier
and fixed train/test splits. CodeCarbon measures host energy during 100 repeated
training and inference runs. The script calculates Software Carbon Intensity
(SCI) directly, then cross-checks historical time-shift scenarios with the
Green Software Foundation's Impact Framework. Elia's Belgian historical grid
data supplies observed hourly intensity values; these are retrospective values,
not forecasts. Hardware embodied carbon uses a documented HP Victus family
proxy because no footprint for the exact host SKU was located.

Glossary
--------
Adult baseline classifier
    The fitted income classifier and the saved train/test data from section 1.
CodeCarbon
    Python telemetry library used to estimate host energy and operational
    emissions while the classifier is measured.
Consumer boundary
    The inference stage, here prediction over the saved test split.
E (energy)
    Energy consumed by one functional unit, measured in kilowatt-hours (kWh).
Elia intensity
    Belgium's hourly consumption-based grid emissions, in grams of carbon
    dioxide equivalent per kilowatt-hour (gCO2e/kWh), including imports.
Embodied emissions, M
    Allocated non-use lifecycle emissions of the host device. The HP proxy
    excludes use-phase electricity to avoid double counting measured energy.
Functional unit, R
    The quantity used to normalize SCI: one complete training run or 1,000
    predictions.
GSF Impact Framework
    Green Software Foundation CLI used here to calculate SCI from a manifest.
Grid intensity, I
    Carbon dioxide equivalent emitted per kWh of electricity, in gCO2e/kWh.
Provider boundary
    The training stage, here one fit of a cloned baseline classifier.
SCI
    Software Carbon Intensity: ((E * I) + M) / R, reported in gCO2e per
    functional unit.
Time-shift scenario
    A counterfactual that holds measured training energy and M constant while
    substituting observed Elia mean, minimum, or maximum hourly intensity.
"""

# ============================================================================
# Imports and measurement assumptions
# ============================================================================
import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import joblib
import pandas as pd
from codecarbon import EmissionsTracker
from sklearn.base import clone

from constants import CLASSIFIER_FILEPATH, SPLITS_FILEPATH

REPETITIONS = 100
HOST_EMBODIED_CARBON_KG = float(os.environ.get("HOST_EMBODIED_CARBON_KG", "126.42"))
HOST_LIFESPAN_YEARS = float(os.environ.get("HOST_LIFESPAN_YEARS", "4"))
HOST_ALLOCATION_SHARE = float(os.environ.get("HOST_ALLOCATION_SHARE", "1"))
HOST_PCF_SOURCE = "HP Victus by 15t-fa, Europe PCF; manufacturing + distribution shares"
ELIA_RECORDS_URL = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets/ods192/records"
ELIA_LOOKBACK_DAYS = 14
ELIA_MINIMUM_CONTIGUOUS_HOURS = 12


# ============================================================================
# CodeCarbon measurement and SCI calculations
# ============================================================================
def measure(function, n_loops):
    """Measure average host energy and runtime for repeated function calls.

    Purpose:
        Use CodeCarbon to measure energy and operational emissions while a
        callable is repeated, then normalize telemetry and wall time per call.

    Args:
        function: Zero-argument callable to execute during measurement.
        n_loops: Positive number of executions to measure.

    Returns:
        A dictionary containing per-call energy, emissions, duration, country,
        and region.
    """
    tracker = EmissionsTracker(
        measure_power_secs=1,
        output_methods=[],
        log_level="error",
    )
    tracker.start()
    start = time.perf_counter()
    try:
        for _ in range(n_loops):
            function()
    finally:
        elapsed_seconds = time.perf_counter() - start
        tracker.stop()

    data = tracker.final_emissions_data
    if data is None:
        raise RuntimeError("CodeCarbon did not return measurement data.")
    # CodeCarbon totals cover every loop; divide to report a single functional unit.
    return {
        "energy_kwh": float(data.energy_consumed) / n_loops,
        "emissions_g": float(data.emissions) * 1000 / n_loops,
        "duration_seconds": elapsed_seconds / n_loops,
        "country": data.country_name,
        "region": data.region,
    }


def embodied_g(total_kg, duration_seconds, lifespan_years, share):
    """Allocate a share of device embodied carbon to a workload by runtime.

    Purpose:
        Amortize the host's non-use lifecycle footprint across its assumed
        service lifetime and allocate the workload's wall-clock share.

    Args:
        total_kg: Host embodied emissions in kilograms of CO2 equivalent.
        duration_seconds: Runtime of one workload functional unit.
        lifespan_years: Assumed service lifetime of the host in years.
        share: Fraction of the time allocation assigned to this workload,
            between 0 and 1 inclusive.

    Returns:
        Allocated embodied emissions in grams of CO2 equivalent.
    """
    if total_kg < 0 or duration_seconds < 0 or lifespan_years <= 0 or not 0 <= share <= 1:
        raise ValueError("Embodied-carbon inputs must be non-negative with positive lifespan and share in [0, 1].")
    lifetime_seconds = lifespan_years * 365 * 24 * 3600
    # Convert kg to g, then allocate by the fraction of total lifetime seconds used.
    return total_kg * 1000 * duration_seconds / lifetime_seconds * share


def sci(energy_kwh, intensity_g_per_kwh, embodied_g_co2e, functional_units):
    """Calculate SCI for one or more functional units.

    Purpose:
        Apply the project equation ``((E * I) + M) / R`` using energy,
        grid intensity, embodied emissions, and functional-unit count.

    Args:
        energy_kwh: Operational energy for the measured workload, in kWh.
        intensity_g_per_kwh: Grid intensity, in gCO2e/kWh.
        embodied_g_co2e: Allocated embodied emissions, in grams of CO2e.
        functional_units: Number of units over which to normalize emissions.

    Returns:
        SCI in grams of CO2 equivalent per functional unit.
    """
    if energy_kwh < 0 or intensity_g_per_kwh < 0 or embodied_g_co2e < 0 or functional_units <= 0:
        raise ValueError("SCI inputs must be non-negative and the functional-unit count must be positive.")
    return (energy_kwh * intensity_g_per_kwh + embodied_g_co2e) / functional_units


def intensity_from_measurement(measurement):
    """Derive grid intensity from CodeCarbon's paired emissions and energy.

    Purpose:
        Calculate the run-time intensity estimate used for the measured
        training and inference SCI scores.

    Args:
        measurement: Dictionary returned by :func:`measure`.

    Returns:
        Grid intensity in gCO2e/kWh.
    """
    energy_kwh = measurement["energy_kwh"]
    if energy_kwh <= 0:
        raise ValueError("CodeCarbon measured zero energy; cannot derive grid intensity for SCI.")
    return measurement["emissions_g"] / energy_kwh


# ============================================================================
# Saved classifier artifacts and historical grid data
# ============================================================================
def load_artifacts():
    """Load the classifier and fixed training/test splits from section 1.

    Purpose:
        Reuse the project's saved model and split without retraining a new
        baseline or changing the evaluation data.

    Args:
        None.

    Returns:
        A tuple containing the fitted classifier, X_train, y_train, X_test,
        and y_test.
    """
    missing = [str(path) for path in (CLASSIFIER_FILEPATH, SPLITS_FILEPATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run 1-classification.ipynb first; missing saved artifacts: " + ", ".join(missing)
        )

    classifier = joblib.load(CLASSIFIER_FILEPATH)
    splits = pd.read_pickle(SPLITS_FILEPATH)
    required_keys = {"X_train", "y_train", "X_test", "y_test"}
    if not required_keys.issubset(splits):
        raise KeyError("Saved classification splits are missing train/test data.")

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("The saved train and test splits must both contain rows.")
    return classifier, X_train, y_train, X_test, y_test


def fetch_elia_intensity_window():
    """Fetch the newest sufficiently long contiguous Elia intensity window.

    Purpose:
        Query Elia's historical Belgian consumption-intensity dataset and
        select the newest sequence of valid hourly observations for a
        retrospective scheduling comparison.

    Args:
        None. The lookback and minimum window length use module constants.

    Returns:
        A list of dictionaries. Each dictionary contains a UTC ``time`` and
        ``intensity`` in gCO2e/kWh.
    """
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=ELIA_LOOKBACK_DAYS)
    where = 'datetime >= "{}" AND datetime <= "{}"'.format(
        start.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        now.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
    )
    query = urlencode({"where": where, "order_by": "datetime desc", "limit": 100})
    request = Request(
        "{}?{}".format(ELIA_RECORDS_URL, query),
        headers={"User-Agent": "adult-sustainability-study/1.0"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError("Could not retrieve Elia's historical grid-intensity data.") from error

    records_by_day = defaultdict(list)
    for item in payload.get("results", []):
        try:
            timestamp = datetime.fromisoformat(item["datetime"].replace("Z", "+00:00"))
            intensity = float(item["consumption"])
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        # Elia may include zero placeholders for missing hours; they are not valid intensities.
        if not math.isfinite(intensity) or intensity <= 0:
            continue
        records_by_day[timestamp.date()].append(
            {"time": timestamp.astimezone(timezone.utc), "intensity": intensity}
        )

    candidate_windows = []
    for records in records_by_day.values():
        ordered = sorted(records, key=lambda record: record["time"])
        current_window = []
        for record in ordered:
            # A gap starts a new candidate interval so missing hours are not interpolated.
            if current_window and record["time"] - current_window[-1]["time"] != timedelta(hours=1):
                if len(current_window) >= ELIA_MINIMUM_CONTIGUOUS_HOURS:
                    candidate_windows.append(current_window)
                current_window = []
            current_window.append(record)
        if len(current_window) >= ELIA_MINIMUM_CONTIGUOUS_HOURS:
            candidate_windows.append(current_window)

    if not candidate_windows:
        raise RuntimeError(
            "Elia returned no valid contiguous intensity window with at least {} hours."
            .format(ELIA_MINIMUM_CONTIGUOUS_HOURS)
        )

    return max(candidate_windows, key=lambda window: window[-1]["time"])


def carbon_scenarios():
    """Build mean, minimum, and maximum scenarios from observed Elia data.

    Purpose:
        Model a same-location time shift using actual historical hourly grid
        intensities instead of assumed multipliers or future forecasts.

    Args:
        None.

    Returns:
        A pair containing scenario dictionaries and the selected observation
        window. Each scenario includes a name, intensity, and UTC time label.
    """
    window = fetch_elia_intensity_window()
    average_intensity = mean(record["intensity"] for record in window)
    lowest = min(window, key=lambda record: record["intensity"])
    highest = max(window, key=lambda record: record["intensity"])
    scenarios = [
        {
            "scenario": "Elia observed-window mean",
            "intensity": average_intensity,
            "time": "{} to {}".format(window[0]["time"].isoformat(), window[-1]["time"].isoformat()),
        },
        {
            "scenario": "lowest observed hourly intensity",
            "intensity": lowest["intensity"],
            "time": lowest["time"].isoformat(),
        },
        {
            "scenario": "highest observed hourly intensity",
            "intensity": highest["intensity"],
            "time": highest["time"].isoformat(),
        },
    ]
    return scenarios, window


# ============================================================================
# GSF Impact Framework manifest integration
# ============================================================================
def run_impact_framework_sci(rows, functional_unit):
    """Run the Impact Framework SCI plugin for supplied workload rows.

    Purpose:
        Serialize operational and embodied measurements to a temporary
        manifest, invoke the installed Impact Framework CLI, and return its
        textual result for comparison with the direct Python calculation.

    Args:
        rows: Iterable of dictionaries with duration, energy, operational
            carbon, embodied carbon, total carbon, and unit count.
        functional_unit: Manifest key naming the normalization unit.

    Returns:
        The Impact Framework CLI's standard output as text.
    """
    cli_path = shutil.which("if-run.cmd") or shutil.which("if-run")
    if cli_path is None:
        raise FileNotFoundError("Impact Framework CLI not found; install it with npm install -g @grnsft/if.")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    input_sections = []
    for row in rows:
        input_sections.extend(
            [
                "        - timestamp: {}".format(timestamp),
                "          duration: {}".format(max(float(row["duration_seconds"]), 1.0)),
                "          energy: {}".format(format(float(row["energy_kwh"]), ".12g")),
                "          carbon-operational: {}".format(format(float(row["carbon_operational_g"]), ".12g")),
                "          carbon-embodied: {}".format(format(float(row["carbon_embodied_g"]), ".12g")),
                "          carbon: {}".format(format(float(row["carbon_total_g"]), ".12g")),
                "          {}: {}".format(functional_unit, format(float(row["unit_count"]), ".12g")),
            ]
        )

    manifest = "\n".join(
        [
            "name: adult-sustainability-sci",
            "description: SCI calculation for the Adult classifier",
            "initialize:",
            "  plugins:",
            "    sci:",
            "      method: Sci",
            "      path: builtin",
            "      config:",
            "        functional-unit: {}".format(functional_unit),
            "tree:",
            "  children:",
            "    workload:",
            "      pipeline:",
            "        compute:",
            "          - sci",
            "      inputs:",
            *input_sections,
            "",
        ]
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        manifest_path = Path(temp_dir) / "manifest.yml"
        manifest_path.write_text(manifest, encoding="utf-8")
        command = '"{}" -m "{}"'.format(cli_path, manifest_path)
        completed = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            "Impact Framework failed ({}): {}".format(
                completed.returncode, completed.stderr or completed.stdout
            )
        )
    return completed.stdout


# ============================================================================
# Command-line workflow and reporting
# ============================================================================
def main():
    """Measure the baseline, calculate SCI, and run time-shift scenarios.

    Purpose:
        Orchestrate artifact loading, repeated CodeCarbon measurements,
        direct SCI calculations, Elia historical scenarios, and the GSF
        Impact Framework cross-check.

    Args:
        None directly. The command-line ``--loops`` option controls repeated
        measurements and defaults to :data:`REPETITIONS`.

    Returns:
        None. Results are printed to standard output.
    """
    parser = argparse.ArgumentParser(description="Measure SCI for the Adult classifier.")
    parser.add_argument(
        "--loops",
        type=int,
        default=REPETITIONS,
        help="Number of fit/predict repetitions (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.loops < 1:
        parser.error("--loops must be at least 1")

    classifier, X_train, y_train, X_test, y_test = load_artifacts()
    # Clone so each timed fit starts from the same unfitted pipeline definition.
    train_measurement = measure(lambda: clone(classifier).fit(X_train, y_train), args.loops)
    predictions = None

    def predict_test_set():
        nonlocal predictions
        predictions = classifier.predict(X_test)

    inference_measurement = measure(predict_test_set, args.loops)
    if predictions is None or len(predictions) != len(y_test):
        raise RuntimeError("Classifier inference did not return one prediction per test row.")

    training_intensity = intensity_from_measurement(train_measurement)
    inference_intensity = intensity_from_measurement(inference_measurement)
    training_embodied = embodied_g(
        HOST_EMBODIED_CARBON_KG,
        train_measurement["duration_seconds"],
        HOST_LIFESPAN_YEARS,
        HOST_ALLOCATION_SHARE,
    )
    inference_embodied = embodied_g(
        HOST_EMBODIED_CARBON_KG,
        inference_measurement["duration_seconds"],
        HOST_LIFESPAN_YEARS,
        HOST_ALLOCATION_SHARE,
    )

    results = pd.DataFrame(
        [
            {
                "stage": "training",
                "boundary": "Provider",
                "loops": args.loops,
                "seconds_per_run": train_measurement["duration_seconds"],
                "energy_kwh_per_run": train_measurement["energy_kwh"],
                "grid_intensity_g_per_kwh": training_intensity,
                "embodied_g_per_unit": training_embodied,
                "sci_gco2e_per_training_run": sci(
                    train_measurement["energy_kwh"],
                    training_intensity,
                    training_embodied,
                    1,
                ),
                "country": train_measurement["country"],
                "region": train_measurement["region"],
            },
            {
                "stage": "test inference",
                "boundary": "Consumer",
                "loops": args.loops,
                "seconds_per_run": inference_measurement["duration_seconds"],
                "energy_kwh_per_run": inference_measurement["energy_kwh"],
                "grid_intensity_g_per_kwh": inference_intensity,
                "embodied_g_per_unit": inference_embodied / (len(X_test) / 1000),
                "sci_gco2e_per_1000_predictions": sci(
                    inference_measurement["energy_kwh"],
                    inference_intensity,
                    inference_embodied,
                    len(X_test) / 1000,
                ),
                "country": inference_measurement["country"],
                "region": inference_measurement["region"],
            },
        ]
    )
    print("CodeCarbon measurements and direct SCI calculation:")
    print(results.to_string(index=False))

    scenario_inputs = []
    scenario_results = []
    scheduling_scenarios, intensity_window = carbon_scenarios()
    for scenario in scheduling_scenarios:
        # Hold measured energy and embodied allocation fixed to isolate intensity's effect.
        operational_g = train_measurement["energy_kwh"] * scenario["intensity"]
        score = sci(
            train_measurement["energy_kwh"],
            scenario["intensity"],
            training_embodied,
            1,
        )
        scenario_results.append(
            {
                "scenario": scenario["scenario"],
                "observed_time_utc": scenario["time"],
                "grid_intensity_g_per_kwh": scenario["intensity"],
                "sci_gco2e_per_training_run": score,
                "reduction_vs_Elia_window_mean_pct": (
                    1 - score / scenario_results[0]["sci_gco2e_per_training_run"]
                )
                * 100
                if scenario_results
                else 0.0,
            }
        )
        scenario_inputs.append(
            {
                "duration_seconds": train_measurement["duration_seconds"],
                "energy_kwh": train_measurement["energy_kwh"],
                "carbon_operational_g": operational_g,
                "carbon_embodied_g": training_embodied,
                "carbon_total_g": operational_g + training_embodied,
                "unit_count": 1,
            }
        )

    print("\nCarbon-aware historical time-shift simulation (energy held constant):")
    print(
        "Elia Belgium consumption-intensity window (UTC):",
        intensity_window[0]["time"].isoformat(),
        "to",
        intensity_window[-1]["time"].isoformat(),
    )
    print(pd.DataFrame(scenario_results).to_string(index=False))
    print(
        "Scheduling inputs are observed historical hourly values from Elia dataset ods192, "
        "not forecasts; the API window can be incomplete."
    )

    impact_output = run_impact_framework_sci(scenario_inputs, "training_runs")
    print("\nImpact Framework SCI output for the training scenarios:")
    print(impact_output)
    print(
        "Embodied-carbon allocation uses {:.2f} kg CO2e, a {:.1f}-year lifetime, "
        "and allocation share {:.3f}. Source proxy: {}. Override with HOST_EMBODIED_CARBON_KG, "
        "HOST_LIFESPAN_YEARS, or HOST_ALLOCATION_SHARE as appropriate."
        .format(
            HOST_EMBODIED_CARBON_KG,
            HOST_LIFESPAN_YEARS,
            HOST_ALLOCATION_SHARE,
            HOST_PCF_SOURCE,
        )
    )


if __name__ == "__main__":
    main()