"""Live end-to-end smoke test for M1 using a real Chaldea Laplace share link + Atlas Academy DB."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import AppSettings
from backend.core.atlas import import_laplace_share

SAMPLE_URL = (
    "https://link.chaldea.center/laplace/share?data=GH4sIAAAAAAACCsVX227bOBD9l3k-C_Cq29vabdECeWqy"
    "T4VRMBZjE5YlRaIMBIH_fUHKt4W3zrpNvZBhaYgZDuecMyP7ldaungyuKqnIpQSZtt2buQA9D7b3VLySCyuKJ4qzDNQu"
    "TW-p4CBb2_XLZ9MvqSD-nSUq_f4oOc8fJW1BTetdU_dhg7VbLP3LdGlcTYXvBgsqXW8eK_txY2tPxZOpegtqG1f7yfD0"
    "1FNRD1UF6t16qIy3f7qDU8z61Xj7Vzt6bUHemnVIVJu13YeuX3rv5tOmtPEIB-tLSYVioMpubEVFHo5af3K2Ku83vqfi2"
    "yv1Gx-8pGSMs-Dq1s5PmyEcVYH6lauqL2XwFYJpqRmkzhLGIARLpGaznc_dJvhwhviZRYRtXY7LcTVeM5Avjwl5MO82V"
    "GhQtaGCCwYyfvWpGagQLBxo2Z4Y81hSrpjM82jeheNOOmtWe7TnNuwXa7HPg2v5kdZdVHUWU40RW1A_tG3T-YeX1lJBd"
    "VNbAs0r0_eTxnTlB-NN2G_RmbqcNHX5MaS4DwBMl6Ze2AN1x5j758F0NqIDAQkFjQQpMuQRLA4uwCW4AtfgCXgKnoHnE"
    "AyCQwgICaEgNEQCkUJkEDkkg-SQAlJCKkgNmUCmkBlkDsWgOJSAklAKSkMlUClUBpVDM2gOLaAltILW0Al0Cp1B50gYE"
    "o5EzDAWOv2XWma7Eu-98S7oLS5utzhIKmFKXFZUzrTWDDlLxluqL-hplE3c9KAaPlKXn4jmqJgzfeyZiQI5k8fYSdW5f"
    "8jwA2mcVCsyxtUbDZRyGQoVKVdqvGv1nztovE6gGDNewoJrcYSD_7OBsoz9RAONUVc20HYGejTz1dDupk6E-vA124JKW"
    "9mF8WF8bUFmvhun317JjxtFhAgB7cjdaIenk9nbVubFdg-mW9jRK87PEzuIuVkHkBjILzvbL5vwDgjYROlezsZvmk3cI"
    "Bu_aW38prWJm9Ymblbb21nEu_PFfk82472Zrwi7h8MvknF4m66MI9T1Dx-O07tz3s1NdVwwXTlOG7EbxyfR8meixT76D"
    "74P303GH0fzMOR-OyHipvSL_49-8Tb9O0ousX8Vf2fsyytS35b8a-YZf9duFL9Ch_yVYPVObFyNzywknnbOP8Q_XjH99"
    "m96SZpdUA4AAA%3D%3D&questId=94164108&phase=1&enemyHash=1_0647_b3119b3"
)


async def main() -> None:
    settings = AppSettings(server="JP")
    plan, sync = await import_laplace_share(SAMPLE_URL, settings=settings, server="JP")
    print("=== Atlas Sync Summary ===")
    print(f"Server: {sync.server}")
    print(f"Servants synced: {sync.servants_synced}")
    print(f"Equips synced:   {sync.equips_synced}")
    print(f"MC synced:       {sync.mc_synced}")
    print(f"Quest synced:    {sync.quest_synced}")
    print(f"Assets downloaded: {sync.assets_downloaded}, from cache: {sync.assets_from_cache}")
    if sync.errors:
        print(f"Sync errors ({len(sync.errors)}): {sync.errors[:5]}")

    print("\n=== Compiled BattlePlan ===")
    print(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
