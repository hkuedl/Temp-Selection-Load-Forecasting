"""Render PNG rule visualizations; no training or RuleCOSI extraction is performed."""
from __future__ import annotations
import argparse
from pathlib import Path

from .core import DEFAULT_ROOT, RULESET_TAG, available_backbones, discover_ruleset, load_bundle
from .plotting import DEFAULT_WIDTH_INCHES, draw_rule_matrix


def parser():
    p=argparse.ArgumentParser(description="Render PNG-only static RuleCOSI RuleMatrix figures (SC-PC by default).")
    p.add_argument("--results-root",type=Path,default=DEFAULT_ROOT)
    p.add_argument("--discriminator",choices=("xgboost","random_forest"),default="xgboost",help="Discriminator whose saved RuleCOSI rules are rendered.")
    p.add_argument("--dataset-group",default="hunan_data_reformed"); p.add_argument("--dataset-name",default="岳阳")
    p.add_argument("--data-dir",type=Path,default=None,help="Optional relocation of the saved raw-data directory; defaults to this ruleset's reproducibility.json.")
    p.add_argument("--data-file",default=None,help="Optional relocation filename; defaults to --sub_data_file saved with this ruleset.")
    p.add_argument("--backbone",default="mlp",help="Explicit backbone; use --list-backbones to inspect choices.")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--history-tag",default="hisTemp_RFalse_UFalse")
    p.add_argument("--temperature-tag",default="-modelTemp_synthetic_forecast-discTemp_synthetic_forecast-errorVar_1.0")
    p.add_argument("--ruleset-tag",default=RULESET_TAG,
                   help="Exact saved rule-method directory (default: %(default)s).")
    p.add_argument("--sample-weight-tag",default="w0")
    p.add_argument("--output-dir",type=Path,default=Path("rule_visualization/output/yueyang_mlp_seed1_sc_pc"))
    p.add_argument("--min-coverage",type=float,default=0); p.add_argument("--min-confidence",type=float,default=0)
    p.add_argument("--force-expand",type=int,nargs="*",default=[])
    p.add_argument("--width",type=float,default=DEFAULT_WIDTH_INCHES,
                   help="Figure width in inches (default: %(default)s); increase for more horizontal space.")
    p.add_argument("--dpi",type=int,default=450)
    p.add_argument("--show-rules", type=int, nargs="+", metavar="RULE_ID", default=[1,2,3,4],
                   help="Show only these original RuleCOSI rule IDs; all other consecutive rules are folded into compact rows.")
    p.add_argument("--per-rule-load-labels",action=argparse.BooleanOptionalAction,default=True,
                   help="Label each load glyph with its anchor-relative time subscript (on by default).")
    p.add_argument("--calendar-glyphs", action="store_true", help="Use the original weekday/holiday cell glyphs instead of compact calendar text.")
    p.add_argument("--show-unused-calendar-columns", action="store_true", help="Retain Time, Weekday, or Workday columns even when no rule in the full ruleset uses them.")
    p.add_argument("--list-backbones",action="store_true")
    return p


def main():
    args=parser().parse_args()
    common=dict(results_root=args.results_root,discriminator=args.discriminator,dataset_group=args.dataset_group,dataset_name=args.dataset_name,history_tag=args.history_tag,temperature_tag=args.temperature_tag,ruleset_tag=args.ruleset_tag,sample_weight_tag=args.sample_weight_tag,seed=args.seed)
    if args.list_backbones:
        print("\n".join(available_backbones(**common))); return
    ruleset=discover_ruleset(backbone=args.backbone,**common)
    bundle=load_bundle(ruleset_dir=ruleset,dataset_name=args.dataset_name,data_dir=args.data_dir,data_file=args.data_file)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    common_plot=dict(min_coverage=args.min_coverage,min_confidence=args.min_confidence,
                     force_expand=args.force_expand,show_rule_ids=args.show_rules,
                     width_inches=args.width,dpi=args.dpi,
                     show_per_rule_load_labels=args.per_rule_load_labels,
                     calendar_glyphs=args.calendar_glyphs,
                     hide_unused_calendar_columns=not args.show_unused_calendar_columns)
    full=draw_rule_matrix(bundle,args.output_dir/"rule_matrix_full",publication=False,**common_plot)
    pub=draw_rule_matrix(bundle,args.output_dir/"rule_matrix_publication",publication=True,**common_plot)
    print(f"Ruleset: {ruleset}\nValidation: {bundle.validation_checks}\nFull: {full}\nPublication: {pub}")


if __name__ == "__main__": main()
