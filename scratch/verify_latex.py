import os
import re
import yaml

def verify():
    base_dir = r'D:\github-drive\Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation\docs\final_report'
    main_tex = os.path.join(base_dir, 'main.tex')
    bib_file = os.path.join(base_dir, 'references.bib')
    
    print("=== 1. Checking main.tex and file existence ===")
    assert os.path.exists(main_tex), "main.tex not found"
    assert os.path.exists(bib_file), "references.bib not found"
    
    with open(main_tex, 'r', encoding='utf-8') as f:
        main_content = f.read()
        
    input_matches = re.findall(r'\\input\{([^}]+)\}', main_content)
    print(f"Found {len(input_matches)} \\input directives:")
    all_tex_files = [main_tex]
    for inp in input_matches:
        full_path = os.path.join(base_dir, inp)
        if not full_path.endswith('.tex'):
            full_path += '.tex'
        exists = os.path.exists(full_path)
        print(f"  {inp}.tex -> {'EXISTS' if exists else 'MISSING'}")
        assert exists, f"Missing input file: {full_path}"
        all_tex_files.append(full_path)

    print("\n=== 2. Checking BibTeX keys ===")
    with open(bib_file, 'r', encoding='utf-8') as f:
        bib_content = f.read()
    bib_keys = set(re.findall(r'@\w+\s*\{\s*([^,\s]+),', bib_content))
    print(f"Found {len(bib_keys)} BibTeX keys in references.bib: {sorted(list(bib_keys))}")

    print("\n=== 3. Checking citations across all tex files ===")
    cited_keys = set()
    for tf in all_tex_files:
        with open(tf, 'r', encoding='utf-8') as f:
            content = f.read()
        for cite_match in re.findall(r'\\cite\{([^}]+)\}', content):
            for k in cite_match.split(','):
                k = k.strip()
                if k:
                    cited_keys.add(k)
                    assert k in bib_keys, f"Citation key '{k}' in {os.path.basename(tf)} not found in references.bib!"
    print(f"All {len(cited_keys)} citations successfully matched in references.bib: {sorted(list(cited_keys))}")

    print("\n=== 4. Checking LaTeX environment matching ===")
    for tf in all_tex_files:
        with open(tf, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        env_stack = []
        for lno, line in enumerate(lines, 1):
            code_line = re.sub(r'%.*$', '', line)
            begins = re.findall(r'\\begin\{([^}]+)\}', code_line)
            ends = re.findall(r'\\end\{([^}]+)\}', code_line)
            for b in begins:
                env_stack.append((b, lno))
            for e in ends:
                assert env_stack, f"Unmatched \\end{{{e}}} at {os.path.basename(tf)}:{lno}"
                last_b, last_lno = env_stack.pop()
                assert last_b == e, f"Mismatched environment: \\begin{{{last_b}}} at line {last_lno} vs \\end{{{e}}} at line {lno} in {os.path.basename(tf)}"
        assert not env_stack, f"Unclosed environments in {os.path.basename(tf)}: {env_stack}"
    print(f"All {len(all_tex_files)} TeX files have strictly matching \\begin and \\end environments!")

    print("\n=== 5. Checking Figure paths ===")
    figures_dir = os.path.join(base_dir, 'figures')
    docs_figures_dir = os.path.abspath(os.path.join(base_dir, '../../docs/figures'))
    graphic_paths = [figures_dir, docs_figures_dir]
    
    referenced_figs = []
    for tf in all_tex_files:
        with open(tf, 'r', encoding='utf-8') as f:
            content = f.read()
        for img in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', content):
            referenced_figs.append((img, os.path.basename(tf)))
            
    print(f"Found {len(referenced_figs)} \\includegraphics references:")
    for fig_name, source_file in referenced_figs:
        found = False
        for p in graphic_paths:
            candidate = os.path.join(p, fig_name)
            if os.path.exists(candidate):
                found = True
                print(f"  {fig_name} (in {source_file}) -> FOUND at {candidate}")
                break
        assert found, f"Figure '{fig_name}' referenced in {source_file} not found in {graphic_paths}!"

    print("\n=== 6. Checking GitHub Actions workflow YAML ===")
    wf_file = r'D:\github-drive\Confidence-Aware-Self-Prompting-for-Robust-Polyp-Segmentation\.github\workflows\build_final_report.yml'
    assert os.path.exists(wf_file), "Workflow file not found"
    with open(wf_file, 'r', encoding='utf-8') as f:
        wf_data = yaml.safe_load(f)
    print("GitHub Actions workflow YAML parsed successfully:")
    print("  Name:", wf_data.get('name'))
    print("  Jobs:", list(wf_data.get('jobs', {}).keys()))

    print("\nALL VERIFICATION CHECKS PASSED WITH 100% SUCCESS!")

if __name__ == '__main__':
    verify()
