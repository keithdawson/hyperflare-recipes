#!/usr/bin/env bash
# install_layer5_k3.sh - install the 3-bit (K=3) Ergo Layer-5 expert shard into a Mia EXL3 model dir.
#
# Usage:  install_layer5_k3.sh [--dry-run] [--rollback] <Mia model dir>
#
#   (default)   verify payload against SHA256SUMS, then replace <dir>/model-experts-05.safetensors
#               with the 3-bit shard.  The file being replaced is NEVER deleted: it is moved to
#               <dir>/_superseded/model-experts-05.safetensors.<label>.<UTC timestamp>.
#   --dry-run   verify and report what would happen; change nothing.
#   --rollback  restore the most recent file from <dir>/_superseded/ (the currently installed
#               shard is moved into _superseded/ in turn, so rollback can itself be undone).
#
# Needs only bash + coreutils (sha256sum, df, stat, mv, cp, date, cut, sort, tail, mkdir, rm).
#
# NOTE: any compiled Flare ".core" (or other pre-built expert cache) that was built from the
# old Layer 5 must be RE-EXPORTED after installing this shard - it does not pick up the new
# weights by itself.  The CPU sidecar and the GPU Elastic loader read the bit width from the
# trellis shape of the shard at start-up, so no config.json edit is needed.
#
# Run it on a LOCAL COPY of the model directory, not on a shared original.

set -euo pipefail
export LC_ALL=C

SHARD="model-experts-05.safetensors"
SHA_MIA_2BIT="3b75ee43ced57c28fd68d054ed357e9b3d0e2685bf1287b7542b9b3c22a23f2c"   # Mia-AiLab 2-bit original (HF LFS oid, rev 0e4091a2)
SHA_GEMINI_4BIT="3954d74bdd68c979fa6d372d76e9e9bc4b1fd181415864cf3beb467dcb1cbb55" # Gemini 4-bit up_proj patch
SHA_K3="09d50c36be5edf2dc3face27d0b0ec22bbaa881aa096b16e9e9498802e61114b"            # this kit: 3-bit up_proj
SUPERSEDED="_superseded"
CHECKSUM_NAMES=(SHA256SUMS sha256sums SHA256SUMS.txt sha256sum.txt checksums.sha256 checksums.txt)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DRY=0
ROLLBACK=0
TARGET=""
TMP_CREATED=""

die()  { echo "ERROR: $*" >&2; exit 1; }
info() { echo "[install-k3] $*"; }
warn() { echo "[install-k3] WARNING: $*" >&2; }

usage() {
    sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

cleanup() {
    # only ever removes the temp file this run created
    if [[ -n "$TMP_CREATED" && -f "$TMP_CREATED" ]]; then
        rm -f -- "$TMP_CREATED"
    fi
}
trap cleanup EXIT

for a in "$@"; do
    case "$a" in
        --dry-run)  DRY=1 ;;
        --rollback) ROLLBACK=1 ;;
        -h|--help)  usage; exit 0 ;;
        -*)         usage >&2; die "unknown option: $a" ;;
        *)          [[ -z "$TARGET" ]] || die "more than one model dir given"; TARGET="$a" ;;
    esac
done
[[ -n "$TARGET" ]] || { usage >&2; die "missing <Mia model dir>"; }

for t in sha256sum df stat mv cp date cut sort tail mkdir rm; do
    command -v "$t" >/dev/null 2>&1 || die "required tool not found: $t"
done

hash_of() { sha256sum -- "$1" | cut -d' ' -f1; }

label_of() {
    case "$1" in
        "$SHA_MIA_2BIT")    echo "mia2bit" ;;
        "$SHA_GEMINI_4BIT") echo "gemini4bit" ;;
        "$SHA_K3")          echo "k3bit" ;;
        *)                  echo "unknown" ;;
    esac
}

human_of() {
    case "$1" in
        mia2bit)    echo "original Mia 2-bit up_proj" ;;
        gemini4bit) echo "Gemini 4-bit up_proj patch" ;;
        k3bit)      echo "3-bit up_proj (this kit)" ;;
        *)          echo "UNKNOWN shard (not a known Mia/Gemini/K3 build)" ;;
    esac
}

# ---------------------------------------------------------------------------------------
# Target dir sanity
# ---------------------------------------------------------------------------------------
[[ -d "$TARGET" ]] || die "not a directory: $TARGET"
TARGET="$(cd "$TARGET" && pwd -P)"
[[ -f "$TARGET/$SHARD" ]] || die "$TARGET does not contain $SHARD - is this a Mia Ergo EXL3 model directory?"
[[ -f "$TARGET/model-experts-01.safetensors" ]] || die "$TARGET does not contain model-experts-01.safetensors - is this a Mia Ergo EXL3 model directory?"
n_shards=$(find "$TARGET" -maxdepth 1 -name 'model-experts-*.safetensors' 2>/dev/null | wc -l)
if [[ "$n_shards" -ne 63 ]]; then
    warn "found $n_shards model-experts-*.safetensors files in $TARGET (full Mia checkpoint has 63)"
fi
[[ -w "$TARGET" ]] || { [[ $DRY -eq 1 ]] || die "target dir is not writable: $TARGET"; }

# ---------------------------------------------------------------------------------------
# Locate / verify the checksum list in the target (optional)
# ---------------------------------------------------------------------------------------
TARGET_SUMS=""
for n in "${CHECKSUM_NAMES[@]}"; do
    if [[ -f "$TARGET/$n" ]]; then TARGET_SUMS="$TARGET/$n"; break; fi
done

# Rewrite only the $SHARD line of a checksum list. $1=file $2=new sha
update_sums_file() {
    local f="$1" newsha="$2" tmp line h rest base found=0
    tmp="$(mktemp "$(dirname "$f")/.sums.XXXXXX")"
    while IFS= read -r line || [[ -n "$line" ]]; do
        h=""; rest=""
        read -r h rest <<<"$line" || true
        base="${rest#\*}"; base="${base##*/}"
        base="${base%$'\r'}"
        if [[ -n "$h" && "$base" == "$SHARD" ]]; then
            found=1
            if [[ "$rest" == \** ]]; then printf '%s %s\n' "$newsha" "${rest%$'\r'}" >>"$tmp"
            else printf '%s  %s\n' "$newsha" "${rest%$'\r'}" >>"$tmp"; fi
        else
            printf '%s\n' "$line" >>"$tmp"
        fi
    done <"$f"
    if [[ $found -eq 0 ]]; then
        rm -f -- "$tmp"
        warn "$(basename "$f") has no line for $SHARD - left unchanged"
        return 0
    fi
    chmod --reference="$f" "$tmp" 2>/dev/null || true
    mv -f -- "$tmp" "$f"
    info "updated $SHARD line in $(basename "$f")"
}

backup_sums() { # $1 = timestamp
    [[ -n "$TARGET_SUMS" ]] || return 0
    cp -p -- "$TARGET_SUMS" "$TARGET/$SUPERSEDED/$(basename "$TARGET_SUMS").$1"
    info "backed up $(basename "$TARGET_SUMS") -> $SUPERSEDED/$(basename "$TARGET_SUMS").$1"
}

# same-filesystem check for _superseded
check_same_fs() {
    local d1 d2
    d1=$(stat -c %d "$TARGET")
    mkdir -p -- "$TARGET/$SUPERSEDED"
    d2=$(stat -c %d "$TARGET/$SUPERSEDED")
    [[ "$d1" == "$d2" ]] || die "$TARGET/$SUPERSEDED is on a different filesystem than $TARGET (mv would copy); aborting"
}

# ---------------------------------------------------------------------------------------
# Identify what is installed now
# ---------------------------------------------------------------------------------------
info "target: $TARGET"
info "hashing currently installed $SHARD ..."
CUR_SHA="$(hash_of "$TARGET/$SHARD")"
CUR_LABEL="$(label_of "$CUR_SHA")"
info "currently installed: $(human_of "$CUR_LABEL")"
info "                     sha256 $CUR_SHA"
[[ "$CUR_LABEL" != "unknown" ]] || warn "unknown shard will be preserved in $SUPERSEDED/ (labelled 'unknown'), never deleted"

TS="$(date -u +%Y%m%dT%H%M%SZ)"

# ---------------------------------------------------------------------------------------
# ROLLBACK
# ---------------------------------------------------------------------------------------
if [[ $ROLLBACK -eq 1 ]]; then
    [[ -d "$TARGET/$SUPERSEDED" ]] || die "no $SUPERSEDED/ directory in $TARGET - nothing to roll back to"
    best=""; best_ts=""
    for f in "$TARGET/$SUPERSEDED/$SHARD".*; do
        [[ -f "$f" ]] || continue
        fts="${f##*.}"
        [[ "$fts" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || continue
        if [[ -z "$best_ts" || "$fts" > "$best_ts" ]]; then best="$f"; best_ts="$fts"; fi
    done
    [[ -n "$best" ]] || die "no $SHARD.<label>.<timestamp> files in $TARGET/$SUPERSEDED - nothing to roll back to"
    info "most recent superseded file: $(basename "$best")"
    info "hashing it ..."
    REST_SHA="$(hash_of "$best")"
    REST_LABEL="$(label_of "$REST_SHA")"
    info "it is: $(human_of "$REST_LABEL") (sha256 $REST_SHA)"
    if [[ "$REST_SHA" == "$CUR_SHA" ]]; then
        die "the most recent superseded file is identical to the installed shard; refusing to roll back (remove nothing, nothing to do)"
    fi
    if [[ $DRY -eq 1 ]]; then
        info "DRY RUN: would move installed ($CUR_LABEL) -> $SUPERSEDED/$SHARD.$CUR_LABEL.$TS"
        info "DRY RUN: would move $(basename "$best") -> $SHARD"
        [[ -z "$TARGET_SUMS" ]] || info "DRY RUN: would back up and update $(basename "$TARGET_SUMS")"
        exit 0
    fi
    check_same_fs
    backup_sums "$TS"
    mv -- "$TARGET/$SHARD" "$TARGET/$SUPERSEDED/$SHARD.$CUR_LABEL.$TS"
    mv -- "$best" "$TARGET/$SHARD"
    [[ -z "$TARGET_SUMS" ]] || update_sums_file "$TARGET_SUMS" "$REST_SHA"
    info "ROLLBACK DONE: $SHARD is now $(human_of "$REST_LABEL")"
    info "previous shard kept as $SUPERSEDED/$SHARD.$CUR_LABEL.$TS"
    info "Re-export any compiled Flare .core built from the other Layer 5."
    exit 0
fi

# ---------------------------------------------------------------------------------------
# INSTALL: verify payload first - nothing in the target is touched before this passes
# ---------------------------------------------------------------------------------------
PAYLOAD="$SCRIPT_DIR/$SHARD"
SUMS="$SCRIPT_DIR/SHA256SUMS"
[[ -f "$PAYLOAD" ]] || die "payload not found next to the installer: $PAYLOAD"
[[ -f "$SUMS" ]]    || die "SHA256SUMS not found next to the installer: $SUMS"

expected=""
while IFS= read -r line || [[ -n "$line" ]]; do
    h=""; rest=""
    read -r h rest <<<"$line" || true
    rest="${rest#\*}"; rest="${rest%$'\r'}"
    if [[ "$rest" == "$SHARD" ]]; then expected="$h"; fi
done <"$SUMS"
[[ -n "$expected" ]] || die "SHA256SUMS has no entry for $SHARD"
[[ "$expected" == "$SHA_K3" ]] || die "SHA256SUMS entry for $SHARD ($expected) does not match the hash built into this installer ($SHA_K3) - kit is inconsistent"

info "verifying payload sha256 ..."
PAY_SHA="$(hash_of "$PAYLOAD")"
if [[ "$PAY_SHA" != "$expected" ]]; then
    die "PAYLOAD CORRUPT: $PAYLOAD sha256 is $PAY_SHA, expected $expected - nothing was changed"
fi
info "payload OK ($PAY_SHA)"
# the other kit files are informational: warn but do not block
( cd "$SCRIPT_DIR" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 ) || warn "some other files listed in SHA256SUMS do not verify (payload itself is fine)"

if [[ "$CUR_SHA" == "$SHA_K3" ]]; then
    info "the 3-bit shard is already installed - nothing to do."
    exit 0
fi

PAY_SIZE=$(stat -c %s "$PAYLOAD")
AVAIL=$(df -P -B1 "$TARGET" | tail -n1 | tr -s ' ' | cut -d' ' -f4)
NEED=$((PAY_SIZE + 67108864))
info "payload size $PAY_SIZE bytes; free space in target filesystem $AVAIL bytes"
(( AVAIL >= NEED )) || die "not enough free space in $TARGET: need $NEED bytes (payload + 64 MiB), have $AVAIL"

BACKUP="$SUPERSEDED/$SHARD.$CUR_LABEL.$TS"
if [[ $DRY -eq 1 ]]; then
    info "DRY RUN: would copy payload to $TARGET/.$SHARD.k3-install.tmp and verify it"
    info "DRY RUN: would move current ($CUR_LABEL) -> $BACKUP"
    info "DRY RUN: would move the verified copy into place as $SHARD"
    [[ -z "$TARGET_SUMS" ]] || info "DRY RUN: would back up and update the $SHARD line of $(basename "$TARGET_SUMS")"
    info "DRY RUN complete - nothing was changed."
    exit 0
fi

check_same_fs
TMP="$TARGET/.$SHARD.k3-install.tmp"
[[ ! -e "$TMP" ]] || die "stale temp file exists: $TMP (left by an interrupted run; inspect and remove it manually)"
TMP_CREATED="$TMP"
info "copying payload to $TMP ..."
cp -- "$PAYLOAD" "$TMP"
info "verifying the copy ..."
COPY_SHA="$(hash_of "$TMP")"
[[ "$COPY_SHA" == "$expected" ]] || die "copied file failed verification ($COPY_SHA != $expected); target untouched"

# Safe order: the new file is complete and verified BEFORE the old one is moved aside, so a failed
# copy can never leave the target without a shard.
backup_sums "$TS"
mv -- "$TARGET/$SHARD" "$TARGET/$BACKUP"
if ! mv -- "$TMP" "$TARGET/$SHARD"; then
    mv -- "$TARGET/$BACKUP" "$TARGET/$SHARD" || true
    die "could not move the new shard into place; original restored"
fi
TMP_CREATED=""
[[ -z "$TARGET_SUMS" ]] || update_sums_file "$TARGET_SUMS" "$expected"

info "INSTALL DONE: $SHARD is now the 3-bit shard (sha256 $expected)"
info "previous shard kept as $BACKUP"
info "undo with: $0 --rollback $TARGET"
info "Re-export any compiled Flare .core that was built from the old Layer 5."
