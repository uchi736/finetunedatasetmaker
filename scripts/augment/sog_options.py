"""SoG の抽出・生成コマンドで共通の入力検査。"""
import json


def parse_extra_body(raw: str) -> dict:
    """追加の設定によって記録した生成条件や入力を上書きさせない。"""
    try:
        extra = json.loads(raw) if raw else {}
    except ValueError:
        extra = None
    return validate_extra_body(extra)


def validate_extra_body(extra: object) -> dict:
    if not isinstance(extra, dict):
        raise ValueError("--extra-body には JSON オブジェクトを指定する。")
    reserved = sorted(extra.keys() & {"model", "messages", "temperature", "max_tokens"})
    if reserved:
        raise ValueError(f"--extra-body で生成条件 {', '.join(reserved)} を上書きすることはできない。")
    return extra
