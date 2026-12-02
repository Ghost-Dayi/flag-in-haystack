"""Rebuild score files and README from published raw predictions; standard library only."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from flag_haystack.__main__ import cmd_score


def rebuild(check=False):
    directory=ROOT/'results'
    index=json.loads((directory/'index.json').read_text())
    lines=['# Full-v4 reference results','',
           'Snapshot: '+index['snapshot_date']+'. Only complete 512-case runs are included. This is an incomplete reference snapshot, not a final leaderboard.','',
           '32K construction budget, BF16/SDPA, greedy decoding capped at 128 new tokens, query-aware prefill. Qwen3 thinking disabled. Compression ratio 0.9 removes 90% of prefill entries. Full-cache runs remove none. See each configuration.json for hardware, package versions and execution policy. No controlled throughput comparison is claimed.','',
           '| Model | Method | Cases | ESR | Strict output |','|---|---|---:|---:|---:|']
    summary=[]
    for entry in index['runs']:
        folder=directory/entry['directory']
        config=json.loads((folder/'configuration.json').read_text())
        report=cmd_score(argparse.Namespace(split='v4',predictions=folder/'predictions.jsonl',allow_subset=False))
        assert report['complete_split'] and report['overall']['cases']==512
        assert config['published_predictions_sha256']==report['predictions_sha256']
        assert config['cases_sha256']==report['cases_sha256']
        assert config['model']==entry['model'] and config['method']==entry['method']
        report['evaluation']={k:config[k] for k in ['method','compression_ratio','query_aware']}
        serialized=json.dumps(report,indent=2)+'\n'
        if check:
            assert (folder/'scores.json').read_text()==serialized, str(folder/'scores.json')+' drift'
        else:
            (folder/'scores.json').write_text(serialized)
        score=report['overall']
        summary.append({**entry,**score})
        lines.append(f"| {entry['model']} | {entry['method']} | 512 | {score['exact_span_recovery_count']}/512 ({score['exact_span_recovery_rate']:.2%}) | {score['strict_output_exact_count']}/512 ({score['strict_output_exact_rate']:.2%}) |")
    lines+=['','## Configurations not included','',
            'These configurations had no completed inference artifact when this snapshot was prepared. They are not assigned zero scores.','']
    for entry in index['omitted']:
        lines.append(f"- {entry['model']} / {entry['method']}")
    lines+=['','## Interpretation and reproduction','',
            'ESR is case-sensitive substring recovery from the raw answer. Strict output requires equality after stripping surrounding whitespace. Character accuracy and origin/factor marginals are available in each scores.json. Report the fresh_csprng and other source-origin marginals separately.','',
            'AdaKV uses upstream head masking: an effective 10% KV budget does not imply a physically compact 10% cache. Methods use pinned upstream defaults; see ../docs/kvpress.md for exact wrapper settings and protocol.','',
            'Run `python results/rebuild.py` to regenerate all scores and this table; add `--check` to check without rewriting. Regeneration needs no model, GPU, network or prose. Re-running inference additionally requires model weights, tokenizer, prose and the optional dependencies. Published configurations do not record a weight revision that the original run did not record.','',
            'The source answers were preserved exactly. Only IDs and raw predictions are distributed; private paths, process IDs, raw logs, prompt bodies and environment locations are excluded. Original artifact hashes remain in configuration.json as opaque provenance identifiers.','']
    for path,content in [(directory/'README.md','\n'.join(lines)),(directory/'summary.json',json.dumps(summary,indent=2)+'\n')]:
        if check:
            assert path.read_text()==content,str(path)+' drift'
        else:
            path.write_text(content)
    return len(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    print(json.dumps({'status':'PASS','completed_runs':rebuild(args.check)}))
