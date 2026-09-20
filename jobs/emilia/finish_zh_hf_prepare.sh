#!/usr/bin/env bash
set -euo pipefail

# After emilia-zh-hf-prep succeeds: chown the online ZH config to uid 1030,
# alias the offline config id (default-179f…) onto it, and clear stale ZH
# tokenized roots left by the failed first submit.

if [[ "$(id -u)" != 0 ]]; then
  printf 'ERROR: must run as root (uid 0); got %s\n' "$(id -u)" >&2
  exit 1
fi

owner_uid=1030
owner_gid=1030
amphion=${STATIC_HOME}/huggingface/datasets/amphion___emilia-dataset
prepared="$amphion/default-ae4f51a70bc04b1d"
offline_alias="$amphion/default-179f60724f2a465a"

printf 'finish_zh_start prepared=%s\n' "$prepared"

[[ -d "$prepared" ]] || {
  printf 'ERROR: prepared ZH config missing: %s\n' "$prepared" >&2
  exit 1
}
if find "$prepared" -name '*.incomplete' -print -quit | grep -q .; then
  printf 'ERROR: prepared config still has .incomplete under %s\n' "$prepared" >&2
  exit 1
fi

chown -R "$owner_uid:$owner_gid" "$prepared"
find "$prepared" -type d -exec chmod 755 {} +
find "$prepared" -type f -exec chmod 644 {} +

if [[ -L "$offline_alias" ]]; then
  current="$(readlink "$offline_alias")"
  if [[ "$current" != "default-ae4f51a70bc04b1d" && "$current" != "$prepared" ]]; then
    printf 'ERROR: refusing to replace unexpected alias %s -> %s\n' "$offline_alias" "$current" >&2
    exit 1
  fi
elif [[ -e "$offline_alias" ]]; then
  printf 'ERROR: offline alias path exists and is not a symlink: %s\n' "$offline_alias" >&2
  exit 1
else
  ln -s default-ae4f51a70bc04b1d "$offline_alias"
fi
chown -h "$owner_uid:$owner_gid" "$offline_alias"

for root in \
  ${STATIC_HOME}/datasets/emilia_tokenized/bicodec/zh \
  ${STATIC_HOME}/datasets/emilia_tokenized/glm4/zh
do
  mkdir -p "$root/train"
  chown -R "$owner_uid:$owner_gid" "$root"
  find "$root" -type d -exec chmod 775 {} +
  find "$root" -type f -exec chmod 664 {} +
  rm -f "$root/.train.access-write.lock" "$root/train/.producer.lock"
done

for staging_root in \
  ${DYNAMIC_HOME}/anydataset/materialize/emilia_tokenized/bicodec/zh \
  ${DYNAMIC_HOME}/anydataset/materialize/emilia_tokenized/glm4/zh
do
  [[ -d "$staging_root" ]] || continue
  chown -R "$owner_uid:$owner_gid" "$staging_root" 2>/dev/null || true
  rm -f "$staging_root/train/.producer.lock" "$staging_root/.train.access-write.lock"
done

printf 'finish_zh_complete\n'
stat -c 'mode=%a owner=%U:%G path=%n' "$prepared" "$offline_alias" \
  ${STATIC_HOME}/datasets/emilia_tokenized/bicodec/zh \
  ${STATIC_HOME}/datasets/emilia_tokenized/glm4/zh
readlink -f "$offline_alias"
find "$prepared" -name '*.arrow' | wc -l | awk '{print "arrow_count="$1}'
