"""PR yazarı yalnızca assignments/<kendi klasörü>/ altını değiştirebilir.

Klasör sahibi assignment-owners.json'dan okunur. Listede olmayan klasörün adı
PR yazarının GitHub kullanıcı adıyla aynı olmalıdır.
"""
import json
import os
import subprocess
import sys


def violations(paths, author, owners):
    bad = []
    for path in paths:
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != "assignments":
            bad.append(path)
            continue
        owner = owners.get(parts[1], parts[1])
        if owner.lower() != author.lower():
            bad.append(path)
    return bad


def gh(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def main():
    repo, number = os.environ["REPO"], os.environ["PR"]
    pr = gh(f"repos/{repo}/pulls/{number}")
    author = pr["user"]["login"]
    if author == repo.split("/")[0]:
        print("Repo sahibi: serbest.")
        return 0
    if pr["head"]["sha"] != os.environ["HEAD_SHA"]:
        print("PR bu sırada değişti; yeni çalışma denetleyecek.")
        return 1
    pages = gh("--paginate", "--slurp", f"repos/{repo}/pulls/{number}/files?per_page=100")
    files = [f for page in pages for f in page]
    if not files or len(files) != pr["changed_files"]:
        print("Dosya listesi boş ya da eksik; PR çok büyük olabilir.")
        return 1
    paths = {p for f in files for p in (f["filename"], f.get("previous_filename")) if p}
    with open(".github/assignment-owners.json", encoding="utf-8") as fh:
        owners = json.load(fh)
    bad = violations(sorted(paths), author, owners)
    for path in bad:
        print(f"İzin yok ({author}): {path!r}")
    if bad:
        print(f"Yalnızca kendi klasörünüze yazabilirsiniz. Yeni klasör: assignments/{author}/")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
