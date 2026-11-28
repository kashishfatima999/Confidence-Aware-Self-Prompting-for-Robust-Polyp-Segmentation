import glob
import re

files = sorted(glob.glob('docs/final_report/**/*.tex', recursive=True))
labels = {}
refs = []
cites = []
unescaped_underscores = []
unbalanced = []

for f in files:
    with open(f, 'r', encoding='utf-8') as fh:
        text = fh.read()
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        # Skip pure comment lines
        stripped = line.lstrip()
        if stripped.startswith('%'):
            continue
        for m in re.finditer(r'\\label\{([^}]+)\}', line):
            labels.setdefault(m.group(1), []).append(f'{f}:{i}')
        for m in re.finditer(r'\\(?:ref|autoref|eqref|pageref)\{([^}]+)\}', line):
            refs.append((m.group(1), f, i, m.group(0)))
        for m in re.finditer(r'\\cite\{([^}]+)\}', line):
            for k in m.group(1).split(','):
                cites.append((k.strip(), f, i))
        for m in re.finditer(r'\\texttt\{([^}]*)\}', line):
            if re.search(r'(?<!\\)_', m.group(1)):
                unescaped_underscores.append((f, i, m.group(0)))
    # Check brace balance (ignoring escaped \{ and \})
    depth = 0
    for ch_idx, ch in enumerate(text):
        if ch == '{' and (ch_idx == 0 or text[ch_idx-1] != '\\'):
            depth += 1
        elif ch == '}' and (ch_idx == 0 or text[ch_idx-1] != '\\'):
            depth -= 1
    if depth != 0:
        unbalanced.append((f, depth))

print('=== LABELS ===')
for k, v in sorted(labels.items()):
    print(f'  {k}: {v}')

print('\n=== ALL REFS ===')
for r, f, i, full in refs:
    status = 'OK' if r in labels else 'MISSING'
    print(f'  [{status}] {full} at {f}:{i} -> {labels.get(r, "NONE")}')

print('\n=== UNESCAPED UNDERSCORES IN TEXTTT ===')
for f, i, full in unescaped_underscores:
    print(f'  {f}:{i}: {full}')

print('\n=== BRACE BALANCE ===')
if unbalanced:
    for f, d in unbalanced:
        print(f'  {f}: depth={d}')
else:
    print('  All files balanced.')

print('\n=== CITES ===')
for k, f, i in cites:
    print(f'  {k} at {f}:{i}')
