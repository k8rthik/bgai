"""Terrain lists for the site's non-original maps, keyed by map id.

Map names come from jsnell/terra-mystica ``stc/common.js`` (lines 410-419).
The terrain is not in that repo (it lives in the site's ``map_variant``
table); these strings come from two third-party GitHub copies:
bcgraham/terra-mystica-docker ``sql/permissions_and_seed.sql`` (Fire & Ice
sides 1 and 2) and pjsavola/terramystica ``tm/MapData.java`` (Loon Lakes
v1.6, Fjords v2.1, lodev letters with ``N`` padding dropped as
``Server/Map.pm`` ``convert_from_lodev`` does). Each one is certified by
its id: a map id is ``sha1_hex`` of the space-joined terrain, and the
loader refuses a terrain that does not hash to the game's ``map_variant``.
"""

from __future__ import annotations

ORIGINAL_ID = "126fe960806d587c78546b30f1a90853b1ada468"
ORIGINAL_2017_VP_ID = "91645cdb135773c2a7a50e5ca9cb18af54c664c4"
FIRE_ICE_1_ID = "95a66999127893f5925a5f591d54f8bcb9a670e6"
FIRE_ICE_2_ID = "be8f6ebf549404d015547152d5f2a1906ae8dd90"
LOON_LAKES_16_ID = "fdb13a13cd48b7a3c3525f27e4628ff6905aa5b1"
FJORDS_21_ID = "2afadc63f4d81e850b7c16fb21a1dcd29658c392"

_ROWS: dict[str, tuple[str, ...]] = {
    FIRE_ICE_1_ID: (
        "E",
        "brown x brown black yellow x gray green red blue yellow blue E",
        "red yellow x blue gray red x x x yellow brown black gray E",
        "green black x x x brown green yellow x x x x E",
        "yellow gray green yellow black x blue red brown x green blue green E",
        "x x brown x x red black green gray x brown black E",
        "green red x x green x x x brown blue x gray red E",
        "gray x yellow gray blue red green x red gray x black E",
        "black blue x black brown gray blue x yellow black x red blue E",
        "gray green x red yellow black yellow x blue brown x brown E",
    ),
    FIRE_ICE_2_ID: (
        "brown gray green blue brown red brown black red blue green red black E",
        "yellow x x yellow black x x yellow green x x yellow E",
        "x x black x gray x green x black x red x x E",
        "green blue yellow x x red blue x red x gray brown E",
        "black brown red blue yellow brown green yellow x x green black red E",
        "gray green x x black gray x x x brown gray yellow E",
        "x x x gray x red x green x yellow black blue brown E",
        "yellow blue brown x x x blue black x gray brown red E",
        "blue black gray blue red green yellow brown gray x blue green gray E",
    ),
    LOON_LAKES_16_ID: (
        "E",
        "gray blue red brown yellow blue yellow red x x green blue E",
        "yellow black green x x black brown x green gray x brown black E",
        "brown x x green red gray x black blue red x yellow E",
        "blue red gray x yellow brown green x x yellow x black red E",
        "green yellow x black blue x x red x gray green brown E",
        "gray x brown gray x yellow x gray x brown black blue red E",
        "red x x x red green brown black yellow x x gray E",
        "yellow blue black x blue gray blue x x gray green x blue E",
        "black brown x green x x x green red brown yellow black E",
    ),
    FJORDS_21_ID: (
        "green black x brown yellow gray black gray yellow red black blue yellow E",
        "blue brown x blue green red x x x x x brown E",
        "gray green red x x brown x black gray brown yellow x gray E",
        "x x x gray x x green red blue green red x E",
        "red gray yellow x blue red x brown yellow gray brown x black E",
        "black brown x green yellow green x gray blue green x gray E",
        "yellow blue x black gray black blue x brown black x green red E",
        "green x brown red brown yellow red x x x red blue E",
        "black x x green blue gray blue x green yellow black brown yellow E",
    ),
}

TERRAINS: dict[str, list[str]] = {
    map_id: " ".join(rows).split() for map_id, rows in _ROWS.items()
}
