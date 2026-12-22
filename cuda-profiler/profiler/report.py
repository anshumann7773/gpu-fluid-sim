"""Writes the results: a short text for the terminal and a page for the browser."""
from collections import defaultdict
from html import escape
from pathlib import Path

from .explain import (WAITING, average, explain, explain_program, lines, percent, waiting)
from .timeline import timeline

COLUMNS = 160                # of the timeline
NAMED = 5                    # kernels with their own color. All others share one.


def duration(nanoseconds):
    for size, unit in ((1e9, "s"), (1e6, "ms"), (1e3, "µs")):
        if nanoseconds >= size:
            return f"{nanoseconds / size:.3g} {unit}" if nanoseconds < 1000 * size else f"{nanoseconds / size:,.0f} {unit}"
    return f"{nanoseconds:.0f} ns"


def to_fix(recording, line):
    """Every reason with a known cost, the most expensive for the whole program first.

    Only the first reason of a kernel counts, because the others can overlap with it.
    """
    found = [(reason.waste, None, reason) for reason in explain_program(line, recording)]
    for kernel in recording.kernels:
        reason = explain(kernel, recording)[0]
        found.append((reason.waste * kernel.nanoseconds / line.total, kernel, reason))
    return sorted((item for item in found if item[0] >= 0.01), key=lambda item: -item[0])


def notes(recording, line):
    """What is good to know but costs nothing that the program could save."""
    return [reason for reason in explain_program(line, recording) if not reason.waste]


def as_text(recording):
    line = timeline(recording)
    out = [f"{recording.gpu.get('name', 'GPU')}: {duration(line.total)}, busy {percent(line.busy / line.total)} "
           f"of the time, {line.launches:,} kernel launches", ""]
    width = max(len(kernel.name) for kernel in recording.kernels[:20])
    for kernel in recording.kernels[:20]:
        reason = explain(kernel, recording)[0]
        out.append(f"{percent(kernel.nanoseconds / line.kernels):>4} {kernel.name:<{width}} "
                   f"{len(kernel.launches):>6,} x {duration(kernel.nanoseconds / len(kernel.launches)):<8} {reason.title}")
    if len(recording.kernels) > 20:
        out.append(f"     and {len(recording.kernels) - 20} more")
    fixes = to_fix(recording, line)
    for note in notes(recording, line):
        out += ["", f"Note: {note.title}. {note.evidence} {note.advice}"]
    if fixes:
        out += ["", "Fix first (about how much of the whole run this costs):"]
        for share, kernel, reason in fixes[:5]:
            out.append(f"{percent(share):>4} {kernel.name + ': ' if kernel else ''}{reason.title}")
            out += [f"     {text}" for text in (reason.evidence, reason.advice) if text]
    return "\n".join(out)


def compare(before, after):
    """How much faster each kernel became, next to what the first recording expected."""
    old, new = defaultdict(float), defaultdict(float)
    for times, recording in ((old, before), (new, after)):
        for kernel in recording.kernels:
            times[kernel.name] += kernel.nanoseconds
    expected = {}
    for kernel in before.kernels:
        expected.setdefault(kernel.name, explain(kernel, before)[0])
    out = [f"{'kernel':<28}{'before':>10}{'after':>10}{'faster':>9}{'expected':>10}  reason"]
    for name in sorted(old.keys() & new.keys(), key=lambda name: -old[name]):
        waste = expected[name].waste
        limit = f"{1 / (1 - waste):.1f}x" if 0 < waste < 0.995 else "-"
        out.append(f"{name:<28}{duration(old[name]):>10}{duration(new[name]):>10}"
                   f"{old[name] / new[name]:>8.1f}x{limit:>10}  {expected[name].title}")
    return "\n".join(out)


# ---- The page ---------------------------------------------------------------------

def columns(recording, colors, line):
    """Cuts the run into equal pieces and adds up what the GPU did in each."""
    start = recording.work[0]["start"]
    width = line.total / COLUMNS
    result = [defaultdict(float) for _ in range(COLUMNS)]
    names = {id(launch): colors.get(id(kernel), "other kernels")
             for kernel in recording.kernels for launch in kernel.launches}
    for item in recording.work:
        name = names.get(id(item), "copies")
        first = int((item["start"] - start) / width)
        last = min(int((item["end"] - start) / width), COLUMNS - 1)
        for column in range(first, last + 1):
            left = start + column * width
            shared = min(item["end"], left + width) - max(item["start"], left)
            result[column][name] += max(shared, 0) / width
    return result


def draw_timeline(recording, line):
    named = recording.kernels[:NAMED]
    colors = {id(kernel): f"{kernel.name} ({kernel.size})" for kernel in named}
    order = [colors[id(kernel)] for kernel in named]
    labels = {colors[id(kernel)]: kernel.name for kernel in named}
    if len(recording.kernels) > NAMED:
        order.append("other kernels")
    if recording.copies:
        order.append("copies")
    slots = {name: f"k{i}" for i, name in enumerate(order[:len(named)])}
    slots |= {"other kernels": "rest", "copies": "copy"}
    height, step = 120, 1000 / COLUMNS
    bars = []
    for number, parts in enumerate(columns(recording, colors, line)):
        y, total = height, sum(parts.values())
        text = f"{duration(number * line.total / COLUMNS)}: " + ", ".join(
            f"{labels.get(name, name)} {percent(parts[name])}" for name in order if parts.get(name, 0) > 0.005)
        shapes = ""
        for name in order:
            # Several streams can add up to more than all of the time.
            size = parts.get(name, 0) / max(total, 1) * height
            if size > 0.3:
                y -= size
                shapes += f'<rect class="{slots[name]}" x="{number * step:.2f}" y="{y:.2f}" width="{step - 0.8:.2f}" height="{size:.2f}"/>'
        bars.append(f'<g><title>{escape(text if total > 0.005 else text + "nothing")}</title>'
                    f'<rect class="hit" x="{number * step:.2f}" y="0" width="{step:.2f}" height="{height}"/>{shapes}</g>')
    legend = "".join(f'<span><i class="{slots[name]}"></i>{escape(labels.get(name, name))}</span>' for name in order)
    return (f'<div class="legend">{legend}<span><i class="none"></i>nothing</span></div>'
            f'<svg viewBox="0 0 1000 {height}" preserveAspectRatio="none" role="img" '
            f'aria-label="What the GPU did over time">{"".join(bars)}</svg>'
            f'<div class="axis"><span>0</span><span>{duration(line.total / 2)}</span><span>{duration(line.total)}</span></div>')


METERS = (("memory_busy", "GPU memory"), ("l2_busy", "L2 cache"), ("l1_busy", "L1 cache and shared memory"),
          ("fma_busy", "Float units"), ("alu_busy", "Integer units"), ("fp64_busy", "Double units"),
          ("special_busy", "Special functions"))


def bar(label, share, text):
    return (f'<div class="bar"><span>{escape(label)}</span><b><i style="width:{min(100 * share, 100):.1f}%"></i></b>'
            f'<em>{text}</em></div>')


def source(recording, file, number):
    code = recording.sources.get(file, [])
    return code[number - 1].strip() if number <= len(code) else ""


def draw_kernel(kernel, recording, line):
    reasons = explain(kernel, recording)
    counters, stalls, places = average(kernel), waiting(kernel), lines(kernel)[:6]
    share = kernel.nanoseconds / line.kernels
    text = "".join(
        f"<li><strong>{escape(reason.title)}.</strong> {escape(reason.evidence)} "
        f"<span>{escape(reason.advice)}</span></li>" for reason in reasons)
    busy = "".join(bar(label, counters[name] / 100, f"{counters[name]:.0f}%")
                   for name, label in METERS if counters.get(name) is not None)
    waits = "".join(bar(WAITING.get(name, {"selected": "nothing: it runs", "not_selected": "its turn"}.get(name, name)),
                        part, percent(part)) for name, part in list(stalls.items())[:6] if part >= 0.01)
    rows = "".join(
        f"<tr><td>{percent(part)}</td><td>{escape(Path(file).name)}:{number}</td>"
        f"<td><code>{escape(source(recording, file, number))}</code></td><td>{escape(WAITING.get(reason, 'nothing: it runs'))}</td></tr>"
        for file, number, part, reason in places if part >= 0.01)
    launch = kernel.launches[0]
    size = "{:,} x {:,} x {:,} blocks of {:,} x {:,} x {:,} threads".format(*launch["grid"], *launch["block"])
    return f"""<details><summary>
<span class="name">{escape(kernel.name)}</span>
<span class="share"><b><i style="width:{100 * share:.1f}%"></i></b>{percent(share)}</span>
<span class="number">{duration(kernel.nanoseconds)}</span>
<span class="number">{len(kernel.launches):,}</span>
<span class="reason">{escape(reasons[0].title)}</span></summary>
<div class="inside"><ul>{text}</ul>
<p>{size}, {launch["registers"]} registers per thread. {len(kernel.counters)} launches measured with hardware counters.</p>
<div class="two">{f'<div><h3>How busy each part of the GPU is</h3>{busy}</div>' if busy else ''}
{f'<div><h3>What warps wait for</h3>{waits}</div>' if waits else ''}</div>
{f'<h3>Where the time goes</h3><table><tr><th>Time</th><th>Line</th><th>Code</th><th>Waiting mostly for</th></tr>{rows}</table>' if rows else ''}
</div></details>"""


STYLE = """
:root{color-scheme:light;--page:#f6f6f4;--card:#fff;--ink:#191919;--soft:#666;--line:#e4e4e0;--track:#cce3fd;
--main:#257de0;--k0:#257de0;--k1:#f47230;--k2:#00b894;--k3:#f2a600;--k4:#ee7fac;--rest:#a3a3a0;--copy:#6a4ce2}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;
--line:#303030;--track:#0e3d7e;--main:#338ced;--k0:#338ced;--k1:#e76624;--k2:#00a888;--k3:#d28e05;--k4:#e24d8b;
--rest:#6b6b69;--copy:#9887ef}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}h1{font-size:24px;margin:0}h2{font-size:17px;margin:32px 0 10px}
h3{font-size:13px;margin:18px 0 6px;color:var(--soft);font-weight:600}p{color:var(--soft);margin:4px 0}
code{font:13px ui-monospace,monospace}.card,details{background:var(--card);border:1px solid var(--line);border-radius:8px}
.card{padding:16px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.tiles div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;color:var(--soft);font-size:13px}
.tiles strong{display:block;font-size:24px;font-weight:600;color:var(--ink)}
ol{margin:0;padding:0;list-style:none}ol li{display:grid;grid-template-columns:64px 1fr;padding:12px 0;border-top:1px solid var(--line)}
ol li:first-child{border:0;padding-top:0}ol li:last-child{padding-bottom:0}ol b{font-size:18px}ol p{margin:0}
svg{display:block;width:100%;height:120px;border-bottom:1px solid var(--line)}.hit{fill:transparent}g:hover .hit{fill:var(--line)}
.k0{fill:var(--k0);background:var(--k0)}.k1{fill:var(--k1);background:var(--k1)}.k2{fill:var(--k2);background:var(--k2)}
.k3{fill:var(--k3);background:var(--k3)}.k4{fill:var(--k4);background:var(--k4)}.rest{fill:var(--rest);background:var(--rest)}
.copy{fill:var(--copy);background:var(--copy)}.none{border:1px solid var(--soft)}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;margin-bottom:12px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.axis{display:flex;justify-content:space-between;color:var(--soft);font-size:12px;margin-top:4px}
summary,.head{display:grid;grid-template-columns:minmax(120px,1.3fr) 150px 80px 70px 2fr;gap:12px;align-items:center;padding:10px 16px;cursor:pointer}
.head{color:var(--soft);font-size:12px;cursor:default;padding-bottom:4px}details{margin-bottom:6px}summary::-webkit-details-marker{display:none}
summary:focus-visible{outline:2px solid var(--main);border-radius:8px}.name{font:13px ui-monospace,monospace;overflow-wrap:anywhere}
.number{text-align:right;font-variant-numeric:tabular-nums}.share{display:flex;align-items:center;gap:8px;font-variant-numeric:tabular-nums}
.share b,.bar b{flex:1;height:8px;background:var(--track);border-radius:4px;overflow:hidden}.share i,.bar i{display:block;height:100%;background:var(--main);border-radius:0 4px 4px 0}
.inside{border-top:1px solid var(--line);padding:12px 16px 16px;overflow-x:auto}.inside ul{margin:0;padding-left:18px}.inside li span{color:var(--soft)}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:0 32px}
.bar{display:grid;grid-template-columns:minmax(120px,1.4fr) 1fr 40px;gap:10px;align-items:center;font-size:13px;padding:2px 0}.bar em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;font-size:13px;width:100%}th{text-align:left;color:var(--soft);font-weight:500}td,th{padding:4px 12px 4px 0;border-bottom:1px solid var(--line)}
@media(max-width:760px){summary{grid-template-columns:1fr 110px 70px}.head{display:none}summary .number:nth-of-type(4){display:none}.reason{grid-column:1/-1;color:var(--soft)}}
"""


def as_page(recording, title):
    line = timeline(recording)
    fixes = "".join(
        f"<li><b>{percent(share)}</b><div><strong>{escape(kernel.name) + ': ' if kernel else ''}{escape(reason.title)}</strong>"
        f"<p>{escape(reason.evidence)} {escape(reason.advice)}</p></div></li>"
        for share, kernel, reason in to_fix(recording, line)[:6])
    tiles = [(duration(line.total), "from first to last GPU work"), (percent(line.busy / line.total), "of it the GPU was busy"),
             (f"{line.launches:,}", "kernel launches"), (duration(line.copies), "copying and filling memory")]
    if recording.clocks:
        clock = sum(item["mhz"] for item in recording.clocks) / len(recording.clocks)
        tiles.append((f"{clock:,.0f} MHz", f"clock, of {recording.clocks[0]['most']:,.0f} possible"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>
<h1>{escape(title)}</h1><p>{escape(recording.gpu.get("name", "GPU"))}</p>
<div class="tiles">{"".join(f"<div><strong>{value}</strong>{label}</div>" for value, label in tiles)}</div>
{f'<h2>Fix first</h2><div class="card"><ol>{fixes}</ol></div><p>About how much of the whole run each one costs.</p>' if fixes else ''}
{"".join(f"<p><strong>{escape(note.title)}.</strong> {escape(note.evidence)} {escape(note.advice)}</p>" for note in notes(recording, line))}
<h2>What the GPU did</h2><div class="card">{draw_timeline(recording, line)}</div>
<h2>Kernels</h2><div class="head"><span>Name</span><span>Share of kernel time</span><span class="number">Total</span>
<span class="number">Launches</span><span>Main reason</span></div>
{"".join(draw_kernel(kernel, recording, line) for kernel in recording.kernels)}
</main></body></html>
"""
