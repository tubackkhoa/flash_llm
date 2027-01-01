#!/bin/sh
# Publishes a built static site (build_web.py) as the gh-pages branch of this repository's origin: GitHub Pages then serves it.
#   sh alpha_trans/deploy_pages.sh out/alpha_trans_web             first time (the branch must not exist yet)
#   sh alpha_trans/deploy_pages.sh out/alpha_trans_web --replace   later: the branch becomes this one new commit
# The branch holds one commit with the generated files only, so that old model files do not pile up in the history.
set -e
SITE=$(cd "$1" && pwd); REPO=$(cd "$(dirname "$0")/.." && pwd); URL=$(git -C "$REPO" remote get-url origin); TMP=$(mktemp -d)
cp -R "$SITE"/. "$TMP"/; touch "$TMP/.nojekyll"; cd "$TMP"
git init -q -b gh-pages; git config user.name "$(git -C "$REPO" config user.name)"; git config user.email "$(git -C "$REPO" config user.email)"
git add -A; git commit -q -m "Alpha-Trans static page: $(python3 -c "import json;v=json.load(open('model/vocab.json'));print(f\"{v['params_m']}M model, step {v['step']}\")")

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
if [ "$2" = "--replace" ]; then git push -q --force "$URL" gh-pages; else git push -q "$URL" gh-pages; fi
git log --oneline -1; cd /; rm -rf "$TMP"
