# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic tests for public preview merge and expansion helpers."""

from __future__ import annotations

import copy
import unittest

from modkit.targets.gt7 import preview_merge
from modkit.targets.gt7.gt4_expansion import _audio_signature, _block, _words
from modkit.tests.test_unit_admission import _table


class TestPreviewMergeHelpers(unittest.TestCase):
    def test_audio_signature_groups_identical_sources(self):
        manifest = {"audio_sources": {"engine": {"sha256": "a"}, "exhaust": {"sha256": "b"}},
                    "file_sha256": {"audio/engine.engn": "e", "audio/exhaust.engn": "x"}}
        phys = {"engine": {"sound_id": 57404}}
        self.assertEqual(_audio_signature(manifest, phys), _audio_signature(copy.deepcopy(manifest), phys))
        other = copy.deepcopy(manifest)
        other["file_sha256"]["audio/exhaust.engn"] = "different"
        self.assertNotEqual(_audio_signature(manifest, phys), _audio_signature(other, phys))
        self.assertEqual(_words([0, 31, 32]), {0, 1})
        self.assertIn(31, _block([10]))
        self.assertNotIn(32, _block([10]))

    def test_localization_and_shop_filter_by_label(self):
        out_loc = {"languages": {"us": {"common": [
            {"category": "CarNameShort", "key": "CNS_existing", "value": "Existing"}]}}}
        src_loc = {"languages": {"us": {"common": [
            {"category": "CarNameShort", "key": "CNS_new__gt4", "value": "New"},
            {"category": "Buddy", "key": "Buddy_new__gt4_100_5", "value": "Hi"},
            {"category": "CarNameShort", "key": "CNS_other__gt4", "value": "Other"},
        ]}}}
        remap = {"UsedCarOwnerCarDescriptionMessages.dmsb": {5: 99}}
        preview_merge.merge_localization(out_loc, src_loc, "new__gt4", remap)
        keys = [o["key"] for o in out_loc["languages"]["us"]["common"]]
        self.assertIn("CNS_new__gt4", keys)
        self.assertIn("Buddy_new__gt4_100_99", keys)
        self.assertNotIn("CNS_other__gt4", keys)

        shop = {"used_car_dealer": {"online_car_shop": {"cars": [
            {"id": 2000, "car_parameter": {"car_label": "existing"}}]}}}
        src = {"used_car_dealer": {"online_car_shop": {"cars": [
            {"id": 2000, "car_parameter": {"car_label": "new__gt4"}},
            {"id": 2001, "car_parameter": {"car_label": "other__gt4"}}]}}}
        preview_merge.merge_shop(shop, src, "new__gt4")
        labels = [c["car_parameter"]["car_label"]
                  for c in shop["used_car_dealer"]["online_car_shop"]["cars"]]
        self.assertEqual(labels, ["new__gt4", "existing"])
        ids = [c["id"] for c in shop["used_car_dealer"]["online_car_shop"]["cars"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_repair_side_brake_links_repoints_wrong_row(self):
        pcl = _table("PartsCategoryList", 248, [
            {0: 200, 8: "pcl_test_car__gt4", 0x34: 900}])
        side = _table("SIDE_BRAKE", 40, [
            {0: 900, 8: "sb_other__gt5_b", 16: "other__gt5"}])
        editors = {"PartsCategoryList.dmsb": pcl, "SIDE_BRAKE.dmsb": side}
        base_man = {"cars": {"test_car__gt4": {"car_id": 1, "model_code": "94000001"}}}
        modified = set()
        repairs = preview_merge.repair_side_brake_links(editors, base_man, modified)
        self.assertEqual(len(repairs), 1)
        new_id = repairs[0]["new"]
        self.assertNotEqual(new_id, 900)
        self.assertEqual(pcl.u32(pcl.rows[0], 0x34), new_id)
        row = next(r for r in side.rows if side.u32(r, 0) == new_id)
        self.assertEqual(side.get_str(row, 8), "sb_test_car__gt4_b")
        self.assertEqual(side.get_str(row, 16), "test_car__gt4")
        self.assertEqual(modified, {"SIDE_BRAKE.dmsb", "PartsCategoryList.dmsb"})
        # A second pass is idempotent.
        self.assertEqual(preview_merge.repair_side_brake_links(editors, base_man, set()), [])

    def test_brand_rows_clone_new_and_reuse_native(self):
        base_tuner = _table("TUNER", 32, [
            {0: 22, 8: "mercedes", 0x10: 5, 0x14: 1, 0x18: "Mercedes"}])
        base_asb = _table("AsiaBrand", 80, [])
        solo_tuner = _table("TUNER", 32, [
            {0: 22, 8: "mercedes", 0x10: 5, 0x14: 1, 0x18: "Mercedes"},
            {0: 170, 8: "newbrand_gt4_1", 0x10: 2, 0x14: 1, 0x18: "New Brand"}])
        solo_asb = _table("AsiaBrand", 80, [
            {0: 11003, 8: "newbrand_gt4_1", 16: "jp", 24: "asia"}])
        src_map = {"TUNER.dmsb": solo_tuner.serialize(), "AsiaBrand.dmsb": solo_asb.serialize()}
        dst = {"TUNER.dmsb": base_tuner, "AsiaBrand.dmsb": base_asb}
        solo_man = {"lotus_manufacturer": {
            "code": "newbrand", "slug": "newbrand_gt4_1", "tuner_id": 170,
            "asiabrand_id": 11003, "reused": False, "logo_paths": ["brand/logo"]}}
        modified = set()
        infos, tuner_map, logos = preview_merge.merge_brand_rows(dst, src_map, solo_man, modified)
        self.assertEqual(infos[0]["tuner_id"], 170)
        self.assertEqual(infos[0]["asiabrand_id"], 11003)
        self.assertEqual(tuner_map[170], 170)
        self.assertEqual(logos, ["brand/logo"])
        self.assertIn("TUNER.dmsb", modified)
        self.assertIn("AsiaBrand.dmsb", modified)

        reused = {"lotus_manufacturer": {
            "code": "mercedes", "slug": "mercedes", "tuner_id": 22, "reused": True}}
        infos, tuner_map, logos = preview_merge.merge_brand_rows(
            {"TUNER.dmsb": base_tuner, "AsiaBrand.dmsb": base_asb},
            src_map, reused, set())
        self.assertTrue(infos[0]["reused"])
        self.assertEqual(infos[0]["tuner_id"], 22)
        self.assertEqual(tuner_map[22], 22)
        self.assertEqual(logos, [])


if __name__ == "__main__":
    unittest.main()
