"""
pull_onet_dwa.py

Pulls O*NET Detailed Work Activities (DWA) for a chosen set of O*NET-SOC
occupation codes, in the same schema as the existing ec2_app/ONET_Data/dwa.csv
file used by SkillExtractor_NitroEnclave:

    Task, DWA Title

Lets expand the skill universe the model matches against (e.g. to
business or other engineering majors) WITHOUT retraining anything,the
embedding pipeline (main.py -> embedd_skill_type()) just re-embeds whatever
is in this CSV.

No API key is needed, free public bulk downloads from
https://www.onetcenter.org/database.html#individual-files

REQUIRED FILES (some O*NET 30.x releases split the data this way; the
"Tasks to DWAs" file only contains IDs, not text, so two more files are
needed to fill in the actual sentences):

  --tasks-to-dwas      "Tasks to DWAs.txt"
                       https://www.onetcenter.org/dl_files/database/db_30_3_text/Tasks%20to%20DWAs.txt
                       Columns: O*NET-SOC Code, Task ID, DWA Element ID (or DWA ID),
                       Date, Domain Source  -- the SOC<->Task<->DWA bridge, IDs only.

  --task-statements    "Task Statements.txt"
                       https://www.onetcenter.org/dl_files/database/db_30_3_text/Task%20Statements.txt
                       Columns include Task ID, Task (the actual task sentence).

  --dwa-reference       "GWAs to IWAs to DWAs.txt"
                       https://www.onetcenter.org/dl_files/database/db_30_3_text/GWAs%20to%20IWAs%20to%20DWAs.txt
                       Columns include DWA ID (or Element ID), DWA Title (the
                       actual skill/activity sentence).

If the release instead ships ONE combined file with all 8 columns
(O*NET-SOC Code, Title, Task ID, Task, DWA ID, DWA Title, Date, Domain
Source) already together, just pass that single file as --tasks-to-dwas
and omit --task-statements / --dwa-reference -- the script detects which
columns are present and skips the joins it doesn't need.

USAGE:

    # Split-file mode (most common for current O*NET 30.x text releases)
    python pull_onet_dwa.py \
        --tasks-to-dwas "ec2_app/ONET_Data/Tasks to DWAs.txt" \
        --task-statements "ec2_app/ONET_Data/Task Statements.txt" \
        --dwa-reference "ec2_app/ONET_Data/GWAs to IWAs to DWAs.txt" \
        --majors finance mechanical_engineering \
        --merge-with "ec2_app/ONET_Data/dwa.csv" \
        --out "ec2_app/ONET_Data/dwa.csv"

    # List occupations and their O*NET-SOC codes first if you don't have them memorized
    python pull_onet_dwa.py --tasks-to-dwas "Tasks to DWAs.txt" --task-statements "Task Statements.txt" --list-titles "financial analyst"

    # Combined single-file mode (older/other releases)
    python pull_onet_dwa.py --tasks-to-dwas "/path/to/combined_tasks_to_dwas.txt" --socs 13-2051.00 --out out.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

# A starter map of common business / engineering majors to O*NET-SOC codes.
MAJOR_SOC_MAP = {
    "business_general": ["13-1111.00", "11-1021.00"],         
    "finance": ["13-2051.00", "13-2052.00"],                  
    "accounting": ["13-2011.00"],                             
    "marketing": ["11-2021.00", "13-1161.00"],                
    "mechanical_engineering": ["17-2141.00"],                
    "electrical_engineering": ["17-2071.00", "17-2072.00"],    
    "civil_engineering": ["17-2051.00"],                       
    "industrial_engineering": ["17-2112.00"],                 
    "chemical_engineering": ["17-2041.00"],                   
}


def _read_onet_text_file(path: str) -> pd.DataFrame:
    """Read a tab-delimited O*NET bulk text file with normalized column names."""
    df = pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    # Normalize column-name variants seen across O*NET database releases.
    rename_map = {
        "DWA Element ID": "DWA ID",
        "DWA Element Name": "DWA Title",
        "Element ID": "DWA ID",
        "Element Name": "DWA Title",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def load_tasks_to_dwas(tasks_to_dwas_path: str, task_statements_path: str = None,
                        dwa_reference_path: str = None) -> pd.DataFrame:
    """
    Builds a unified dataframe with at least: O*NET-SOC Code, Task, DWA Title.

    Handles two cases:
      1. COMBINED file: --tasks-to-dwas already has Task and DWA Title columns
         (some O*NET releases ship one denormalized file). Used as-is.
      2. SPLIT files (current O*NET 30.x text release): --tasks-to-dwas only has
         O*NET-SOC Code, Task ID, DWA ID. Requires --task-statements (Task ID -> Task)
         and --dwa-reference (DWA ID -> DWA Title) to join in the actual text.
    """
    bridge = _read_onet_text_file(tasks_to_dwas_path)

    have_task_text = "Task" in bridge.columns
    have_dwa_text = "DWA Title" in bridge.columns

    if have_task_text and have_dwa_text:
        required = {"O*NET-SOC Code", "Task", "DWA Title"}
        missing = required - set(bridge.columns)
        if missing:
            raise ValueError(f"Combined file is missing columns: {missing}. Found: {list(bridge.columns)}")
        return bridge

    # Split-file case
    if "Task ID" not in bridge.columns or "DWA ID" not in bridge.columns or "O*NET-SOC Code" not in bridge.columns:
        raise ValueError(
            f"--tasks-to-dwas file doesn't look like a Tasks-to-DWAs bridge file. "
            f"Found columns: {list(bridge.columns)}"
        )

    if not have_task_text:
        if not task_statements_path:
            raise ValueError(
                "--tasks-to-dwas has no 'Task' text column, so --task-statements "
                "(path to 'Task Statements.txt') is required to join in task text."
            )
        tasks = _read_onet_text_file(task_statements_path)
        if "Task ID" not in tasks.columns or "Task" not in tasks.columns:
            raise ValueError(
                f"--task-statements file missing 'Task ID'/'Task' columns. Found: {list(tasks.columns)}"
            )
        bridge = bridge.merge(tasks[["Task ID", "Task"]].drop_duplicates(), on="Task ID", how="left")

    if not have_dwa_text:
        if not dwa_reference_path:
            raise ValueError(
                "--tasks-to-dwas has no 'DWA Title' text column, so --dwa-reference "
                "(path to 'GWAs to IWAs to DWAs.txt') is required to join in DWA text."
            )
        dwas = _read_onet_text_file(dwa_reference_path)
        if "DWA ID" not in dwas.columns or "DWA Title" not in dwas.columns:
            raise ValueError(
                f"--dwa-reference file missing 'DWA ID'/'DWA Title' columns. Found: {list(dwas.columns)}"
            )
        bridge = bridge.merge(dwas[["DWA ID", "DWA Title"]].drop_duplicates(), on="DWA ID", how="left")

    unresolved_tasks = bridge["Task"].isna().sum() if "Task" in bridge.columns else len(bridge)
    unresolved_dwas = bridge["DWA Title"].isna().sum() if "DWA Title" in bridge.columns else len(bridge)
    if unresolved_tasks:
        print(f"WARNING: {unresolved_tasks} rows could not be matched to Task text (Task ID not found in --task-statements).", file=sys.stderr)
    if unresolved_dwas:
        print(f"WARNING: {unresolved_dwas} rows could not be matched to DWA Title text (DWA ID not found in --dwa-reference).", file=sys.stderr)

    bridge = bridge.dropna(subset=["Task", "DWA Title"])
    return bridge


def filter_by_soc(df: pd.DataFrame, soc_codes: list[str]) -> pd.DataFrame:
    """Filter the bulk dataframe down to the requested O*NET-SOC codes."""
    soc_set = set(soc_codes)
    out = df[df["O*NET-SOC Code"].isin(soc_set)].copy()
    found = set(out["O*NET-SOC Code"].unique())
    missing = soc_set - found
    if missing:
        print(f"WARNING: no rows found for SOC codes: {sorted(missing)}", file=sys.stderr)
    return out


def to_skill_extractor_schema(df: pd.DataFrame, dedupe: bool = True) -> pd.DataFrame:
    """
    Reduce to the exact two columns the existing pipeline expects:
        Task, DWA Title
    (matching ec2_app/ONET_Data/dwa.csv). Optionally dedupe identical
    (Task, DWA Title) pairs, since a task can map to >1 DWA and vice versa.
    """
    out = df[["Task", "DWA Title"]].copy()
    if dedupe:
        out = out.drop_duplicates().reset_index(drop=True)
    return out


def list_matching_titles(df: pd.DataFrame, keyword: str, titles_df: pd.DataFrame = None) -> None:
    """
    Helper: print O*NET-SOC code + title for occupations matching a keyword.
    """
    source = df
    if "Title" not in source.columns:
        if titles_df is not None and "Title" in titles_df.columns:
            source = source.merge(
                titles_df[["O*NET-SOC Code", "Title"]].drop_duplicates(),
                on="O*NET-SOC Code", how="left"
            )
        else:
            print(
                "No 'Title' column available to search -- pass --task-statements "
                "so occupation titles can be looked up.", file=sys.stderr
            )
            return

    matches = (
        source[["O*NET-SOC Code", "Title"]]
        .drop_duplicates()
        .loc[lambda d: d["Title"].str.contains(keyword, case=False, na=False)]
    )
    if matches.empty:
        print(f"No occupations matched '{keyword}'.")
        return
    for _, row in matches.iterrows():
        print(f"{row['O*NET-SOC Code']}\t{row['Title']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--tasks-to-dwas", required=True,
        help="Path to 'Tasks to DWAs.txt' (tab-delimited). May be ID-only or combined with text."
    )
    parser.add_argument(
        "--task-statements", default=None,
        help="Path to 'Task Statements.txt' -- required if --tasks-to-dwas has no 'Task' text column."
    )
    parser.add_argument(
        "--dwa-reference", default=None,
        help="Path to 'GWAs to IWAs to DWAs.txt' -- required if --tasks-to-dwas has no 'DWA Title' text column."
    )
    parser.add_argument(
        "--socs", nargs="*", default=None,
        help="O*NET-SOC codes to pull, e.g. 13-2051.00 17-2141.00. "
             "Mutually exclusive with --majors."
    )
    parser.add_argument(
        "--majors", nargs="*", default=None, choices=sorted(MAJOR_SOC_MAP.keys()),
        help="Named majors to pull (uses the built-in MAJOR_SOC_MAP). "
             f"Choices: {sorted(MAJOR_SOC_MAP.keys())}"
    )
    parser.add_argument(
        "--list-titles", default=None,
        help="Instead of pulling DWAs, list O*NET-SOC codes + titles matching this keyword and exit."
    )
    parser.add_argument(
        "--merge-with", default=None,
        help="Path to an existing dwa.csv (e.g. the current CS-only file) to merge results into."
    )
    parser.add_argument(
        "--out", default="dwa_expanded.csv",
        help="Output CSV path, written in the same schema as ec2_app/ONET_Data/dwa.csv"
    )
    args = parser.parse_args()

    if args.list_titles:
        # Listing titles only needs the SOC<->Task bridge + Task Statements
        # (for Title text)  it should work even without dwa-reference,
        # so load just the bridge file directly rather than the full join.
        bridge = _read_onet_text_file(args.tasks_to_dwas)
        titles_df = _read_onet_text_file(args.task_statements) if args.task_statements else None
        list_matching_titles(bridge, args.list_titles, titles_df)
        return

    df = load_tasks_to_dwas(args.tasks_to_dwas, args.task_statements, args.dwa_reference)

    soc_codes = list(args.socs) if args.socs else []
    if args.majors:
        for m in args.majors:
            soc_codes.extend(MAJOR_SOC_MAP[m])
    soc_codes = sorted(set(soc_codes))

    if not soc_codes:
        parser.error("Provide --socs and/or --majors (or use --list-titles to browse).")

    print(f"Pulling DWAs for {len(soc_codes)} SOC code(s): {soc_codes}")
    filtered = filter_by_soc(df, soc_codes)
    new_skills = to_skill_extractor_schema(filtered)
    print(f"Found {len(new_skills)} unique (Task, DWA Title) pairs.")

    if args.merge_with:
        existing = pd.read_csv(args.merge_with, dtype=str)
        existing.columns = [c.strip() for c in existing.columns]
        if "DWA Title" not in existing.columns or "Task" not in existing.columns:
            raise ValueError(
                f"--merge-with file does not have expected 'Task'/'DWA Title' columns. "
                f"Found: {list(existing.columns)}"
            )
        before = len(existing)
        combined = pd.concat([existing[["Task", "DWA Title"]], new_skills], ignore_index=True)
        combined = combined.drop_duplicates().reset_index(drop=True)
        print(f"Merged: {before} existing + {len(new_skills)} new -> {len(combined)} total unique rows")
        new_skills = combined

    new_skills.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Wrote {len(new_skills)} rows to {args.out}")
    print(
        "\nNext step: point ec2_app/main.py's onet_path at this file "
        "(or overwrite ONET_Data/dwa.csv) and re-run the pipeline -- "
        "no model retraining needed, embedd_skill_type() will re-embed "
        "the new skill set automatically."
    )


if __name__ == "__main__":
    main()
