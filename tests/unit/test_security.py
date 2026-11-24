from __future__ import annotations

from electric_castle.security import (
    generate_token,
    hash_secret,
    parse_token,
    scope_level,
    secret_matches,
)


def test_generated_tokens_parse_and_verify() -> None:
    t = generate_token()
    parsed = parse_token(t.token)
    assert parsed is not None
    prefix, secret = parsed
    assert prefix == t.prefix
    assert secret_matches(secret, t.secret_hash)
    assert not secret_matches(secret + "x", t.secret_hash)
    assert t.secret_hash == hash_secret(secret)
    assert generate_token().token != t.token


def test_malformed_tokens() -> None:
    for bad in ["", "ec_short_x", "xx_00000000_" + "a" * 43, "ec_0000000g_" + "a" * 43]:
        assert parse_token(bad) is None


def test_scope_hierarchy() -> None:
    assert scope_level(["read"]) == 1
    assert scope_level(["read", "admin"]) == 3
    assert scope_level([]) == 0
    assert scope_level(["bogus"]) == 0
