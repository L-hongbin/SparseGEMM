import json
from pathlib import Path

root=Path('perf_sglang_lengths')
rows=[]
for p in sorted(root.glob('*_*.jsonl')):
    if p.name.endswith('.jsonl'):
        try:d=json.loads(p.read_text().splitlines()[-1])
        except Exception:continue
        parts=p.stem.split('_')
        if len(parts)<3:continue
        # kind_variant_length, where variant can contain underscores
        kind=parts[0]; length=int(parts[-1]); variant='_'.join(parts[1:-1])
        d.update(kind=kind,variant=variant,length=length)
        rows.append(d)
assert len(rows)==39,len(rows)
dense={(r['kind'],r['length']):r for r in rows if r['variant']=='dense'}
for r in rows:
    b=dense[(r['kind'],r['length'])]
    r['output_delta_pct']=100*(r['output_throughput']/b['output_throughput']-1)
    r['latency_delta_pct']=100*(r['latency']/b['latency']-1)
rows.sort(key=lambda r:({'bf16':0,'fp8':1,'nvfp4':2}[r['kind']],r['length'],r['variant']))
summary={'conditions':{'batch':64,'input_tokens_per_request':9006,'lengths':[4096,8192,16384], 'dataset':'sglang one_batch_server random-ids','ignore_eos':True},'rows':rows}
Path('perf_sglang_lengths.json').write_text(json.dumps(summary,indent=2))
md=['# SGLang 长序列效率补测','', '**口径**　使用 SGLang `one_batch_server`，单卡 TP=1，64 路并发，随机 token 输入 9,006 tokens/请求，关闭 EOS，固定生成 4,096、8,192、16,384 tokens，每个配置运行一次。记录端到端延迟、最后请求 TTFT、输入吞吐、输出吞吐、整体吞吐和解码阶段 generation throughput。输出吞吐变化率按同精度、同生成长度的稠密配置计算。','', '| 精度 | 长度 | 配置 | 延迟(s) | TTFT(s) | 输入 tok/s | 输出 tok/s | 整体 tok/s | 解码 tok/s | 输出吞吐变化 |','|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    md.append(f"| {r['kind'].upper()} | {r['length']:,} | {r['variant']} | {r['latency']:.2f} | {r['last_ttft']:.2f} | {r['input_throughput']:.2f} | {r['output_throughput']:.2f} | {r['overall_throughput']:.2f} | {r['last_gen_throughput']:.2f} | {r['output_delta_pct']:+.2f}% |")
md += ['', '## 读法', '', '正值表示输出吞吐高于同精度同长度稠密版，负值表示低于稠密版。TTFT 是最后一个请求获得首 token 的时间，解码 tok/s 是 SGLang 服务端最后一段 generation throughput。该补测使用随机 token 输入和固定输出长度，适合比较系统效率，不代表自然任务质量。']
Path('perf_sglang_lengths.md').write_text('\n'.join(md)+'\n')
Path('/mnt/data/perf_sglang_lengths.md').write_text('\n'.join(md)+'\n')
Path('/mnt/data/perf_sglang_lengths.json').write_text(json.dumps(summary,indent=2))
print('rows',len(rows))
for kind in ('bf16','fp8','nvfp4'):
 for length in (4096,8192,16384):
  print(kind,length,[(r['variant'],round(r['output_throughput'],2),round(r['output_delta_pct'],2)) for r in rows if r['kind']==kind and r['length']==length])
