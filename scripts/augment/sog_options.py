"""SoG の抽出・生成コマンドで共通の入力検査。"""
import json

# 追加のリクエスト設定 (--extra-body) で指定できる項目。思考の量と、採否の記録を変えない標本化の設定だけを許す。
# 出力の長さ・本数・形式を変える項目 (max_completion_tokens・n・stream・stop・response_format など) と、
# 記録する生成条件 (model・messages・temperature・max_tokens) は指定できない。
ALLOWED = ("reasoning_effort", "chat_template_kwargs", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty")


def parse_extra_body(raw: str) -> dict:
    """追加のリクエスト設定 (JSON の文字列) を読み、検査する。"""
    try:
        extra = json.loads(raw) if raw else {}
    except ValueError:
        extra = None
    return validate_extra_body(extra)


def validate_extra_body(extra: object) -> dict:
    if not isinstance(extra, dict):
        raise ValueError("追加のリクエスト設定には、JSON のオブジェクトを指定する。")
    bad = sorted(set(extra) - set(ALLOWED))
    if bad:
        raise ValueError(f"追加のリクエスト設定に、指定できない項目 {', '.join(bad)} がある。指定できる項目は {', '.join(ALLOWED)} である。")
    return extra
