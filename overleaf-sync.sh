#!/usr/bin/env bash
#
# Sincroniza as pastas de projetos Overleaf com seus projetos na web, usando
# git subtree. O token de acesso ao Overleaf fica guardado no keychain do
# macOS (não neste arquivo, não no repositório).
#
#   ./overleaf-sync.sh pull  [alvo]   # traz para o repo as edições feitas no Overleaf
#   ./overleaf-sync.sh push  [alvo]   # envia para o Overleaf os commits feitos no repo
#   ./overleaf-sync.sh status [alvo]  # mostra as diferenças, sem alterar nada
#   ./overleaf-sync.sh bootstrap [alvo]  # (uma única vez) vincula o repo ao Overleaf
#
# [alvo] é opcional e escolhe qual projeto sincronizar (padrão: dissertacao):
#   dissertacao   -> dissertacao/overleaf-dissertacao        (remote overleaf)
#   apresentacao  -> dissertacao/overleaf-apresentacao-final (remote overleaf-apres)
#   bracis        -> dissertacao/overleaf-bracis-apresentacao (remote overleaf-bracis-apres)
#
# Fluxo recomendado: sempre 'pull' ANTES de editar e 'push' DEPOIS de commitar.
#
set -euo pipefail

BRANCH="main"

# Seleciona PREFIX e REMOTE conforme o projeto-alvo.
case "${2:-dissertacao}" in
  dissertacao)
    PREFIX="dissertacao/overleaf-dissertacao"
    REMOTE="overleaf"
    ;;
  apresentacao)
    PREFIX="dissertacao/overleaf-apresentacao-final"
    REMOTE="overleaf-apres"
    ;;
  bracis)
    PREFIX="dissertacao/overleaf-bracis-apresentacao"
    REMOTE="overleaf-bracis-apres"
    ;;
  *)
    echo "alvo desconhecido: '${2}'. Use 'dissertacao', 'apresentacao' ou 'bracis'." >&2
    exit 1
    ;;
esac

cd "$(git rev-parse --show-toplevel)"

require_clean() {
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "ERRO: há mudanças não commitadas. Faça commit antes de sincronizar." >&2
    git status --short
    exit 1
  fi
}

case "${1:-}" in
  pull)
    # Traz as edições do Overleaf para o main, mapeando a raiz do projeto
    # Overleaf para dentro do prefixo. Merge normal (não git-subtree-pull,
    # que tropeça na metadata quando o Overleaf faz autosave).
    require_clean
    git fetch "$REMOTE" "$BRANCH"
    if ! git merge --allow-unrelated-histories -X subtree="$PREFIX" --no-edit \
           "$REMOTE/$BRANCH" -m "sync: pull do Overleaf ($PREFIX)"; then
      echo "CONFLITO ao trazer as edições do Overleaf. Resolva os conflitos, então:"
      echo "  git add <arquivos> && git commit"
      exit 1
    fi
    echo "OK. Lembre de 'git push origin main' para levar as mudanças ao GitHub."
    ;;
  push)
    # O Overleaf proíbe force-push e o head dele pode estar à frente (autosave).
    # 1) Traz antes as edições do Overleaf para o main (mesmo merge do 'pull').
    # 2) Monta o conteúdo do repo EM CIMA do head atual do Overleaf e faz push normal.
    # 3) Registra no main o commit enviado. Sem esse registro, o próximo 'pull'
    #    acha um ancestral comum antigo e gera conflitos falsos.
    require_clean
    git fetch "$REMOTE" "$BRANCH"
    if ! git merge --allow-unrelated-histories -X subtree="$PREFIX" --no-edit \
           "$REMOTE/$BRANCH" -m "sync: pull do Overleaf ($PREFIX)"; then
      echo "CONFLITO: o Overleaf tem edições que divergem do repo."
      echo "Resolva os conflitos (git add <arquivos> && git commit) e rode o push de novo."
      exit 1
    fi
    git branch -D _ovl_tmp >/dev/null 2>&1 || true
    git subtree split --prefix="$PREFIX" -b _ovl_tmp
    git checkout _ovl_tmp
    if ! git merge --no-edit "$REMOTE/$BRANCH" \
           -m "sync: incorpora head do Overleaf antes do push"; then
      git merge --abort 2>/dev/null || true
      git checkout main; git branch -D _ovl_tmp >/dev/null 2>&1 || true
      echo "CONFLITO: o Overleaf tem edições que divergem do repo."
      echo "Rode './overleaf-sync.sh pull ${2:-dissertacao}', resolva os conflitos, commite, e tente o push de novo."
      exit 1
    fi
    if ! git push "$REMOTE" "_ovl_tmp:$BRANCH"; then
      git checkout main; git branch -D _ovl_tmp >/dev/null 2>&1 || true
      echo "ERRO: push rejeitado (o Overleaf mudou durante o processo)."
      echo "Feche o editor do Overleaf, espere alguns segundos e tente de novo."
      exit 1
    fi
    git checkout main
    # Só registra se o que foi enviado é idêntico à pasta no main. Assim nenhuma
    # edição do Overleaf é marcada como incorporada sem estar de fato no repo.
    if git diff --quiet _ovl_tmp "HEAD:$PREFIX"; then
      git merge -s ours --allow-unrelated-histories --no-edit \
        -m "sync: registra push no Overleaf ($PREFIX)" _ovl_tmp
    else
      echo "AVISO: o conteúdo enviado difere da pasta no repo; push não registrado."
      echo "Rode './overleaf-sync.sh pull ${2:-dissertacao}' para trazer as diferenças."
    fi
    git branch -D _ovl_tmp >/dev/null 2>&1 || true
    echo "OK. Overleaf atualizado com o estado do repositório."
    ;;
  status)
    git fetch "$REMOTE" "$BRANCH" >/dev/null 2>&1 || true
    echo "Diferenças entre o Overleaf (remoto) e o repo local, na pasta $PREFIX:"
    git diff --stat "$REMOTE/$BRANCH" "HEAD:$PREFIX" 2>/dev/null \
      || echo "(não foi possível comparar; rode 'bootstrap' se ainda não sincronizou)"
    ;;
  bootstrap)
    # Vincula o repo ao Overleaf SEM force-push (o Overleaf proíbe force).
    # Estratégia: monta um histórico que descende do head atual do Overleaf,
    # mas com o CONTEÚDO do repositório (merge -s ours), e faz push normal.
    require_clean
    echo "Bootstrap: vincula o repositório ao Overleaf (push normal, sem force)."
    echo ">> IMPORTANTE: NÃO edite o projeto no Overleaf enquanto isto roda."
    echo "   (Cada edição no editor vira um commit e faz o push falhar.)"
    read -r -p "Digite 'sim' para continuar: " ans
    [ "$ans" = "sim" ] || { echo "Cancelado."; exit 1; }
    git fetch "$REMOTE" "$BRANCH"
    git branch -D _ovl_tmp >/dev/null 2>&1 || true
    git subtree split --prefix="$PREFIX" -b _ovl_tmp
    git checkout _ovl_tmp
    git merge --allow-unrelated-histories -s ours "$REMOTE/$BRANCH" \
      -m "join: histórico do Overleaf (conteúdo reconciliado do repositório)"
    if ! git push "$REMOTE" "_ovl_tmp:$BRANCH"; then
      git checkout main
      git branch -D _ovl_tmp >/dev/null 2>&1 || true
      echo "ERRO: push rejeitado (o Overleaf mudou durante o processo)."
      echo "Feche o editor do Overleaf, espere alguns segundos e rode o bootstrap de novo."
      exit 1
    fi
    git checkout main
    git subtree pull --prefix="$PREFIX" "$REMOTE" "$BRANCH" -m "sync: join inicial com o Overleaf"
    git branch -D _ovl_tmp >/dev/null 2>&1 || true
    echo "OK. Repositório vinculado ao Overleaf."
    echo "Rode 'git push origin main' para levar o join ao GitHub."
    ;;
  *)
    echo "uso: $0 {pull|push|status|bootstrap} [dissertacao|apresentacao|bracis]" >&2
    exit 1
    ;;
esac
