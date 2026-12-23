# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Offline invariants for conversion of GT5 materials, instruments and brakes."""
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from modkit.frontends.gt5 import mdl3
from modkit.targets.gt7 import brake_surfaces, cabin_light, dial_backing, ground_mask
from modkit.targets.gt7 import source_surfaces as surface


class TestSourceSurfaces(unittest.TestCase):
    def test_colour_before_half_uv(self):
        attr = SimpleNamespace(dtype=3, count=4)
        data = np.array([[.25, .5, .75, 1, -2.5, 3.75, 0, 0]], '>f2').view('u1')
        np.testing.assert_array_equal(mdl3._source_uv(data,attr,mdl3._source_width(attr)),[[-2.5,3.75]])
        attr.dtype = 1
        data = np.array([[-128,48,0,0],[16432,16240,0,0]],'>i2').view('u1')
        uv = mdl3._source_uv(data,attr,0)
        self.assertTrue(surface.fixed_sheet(uv))
        self.assertFalse(surface.fixed_sheet(uv*2))
        self.assertFalse(surface.fixed_sheet(uv[:1]))

    def test_fixed_sheet_window_bleed(self):
        half_bleed = np.array([[0.0, 0.0], [16382 / 32768, 16744 / 32768]], dtype=np.float32)
        self.assertTrue(surface.fixed_sheet(half_bleed))
        full = np.array([[14 / 32768, 0.0], [32766 / 32768, 0.99]], dtype=np.float32)
        self.assertFalse(surface.fixed_sheet(full))
        self.assertFalse(surface.fixed_sheet(np.array([[0.0, 0.0], [0.53, 0.5]], dtype=np.float32)))

    def test_authored_normals_must_agree_with_faces(self):
        smooth = np.eye(3)
        np.testing.assert_array_equal(mdl3._authored_normals(smooth,-smooth),smooth)
        normal = smooth.copy()
        normal[0,:2] = [.96,.28]
        normal[1,1] = -1
        result = mdl3._authored_normals(smooth,normal)
        np.testing.assert_array_equal(result[0],normal[0])
        np.testing.assert_array_equal(result[1],smooth[1])

    def test_repeated_triangle_uv_derivatives(self):
        uv = np.array([[-.2,.2],[1.1,.3],[1.4,1.2],[3.1,1.4]],'f4')
        idx = np.array([0,1,2,1,3,2])
        pos = np.arange(12).reshape(4,3)
        n = np.ones_like(pos)
        counts = surface.repeat_counts(uv,idx)
        xyz,_,local,order = surface.rebase((pos,n,uv,idx),counts)
        self.assertGreater(len(xyz),len(pos))
        np.testing.assert_array_equal(xyz[order],pos[idx])
        delta = (local[order]*counts-uv[idx]).reshape(-1,3,2)
        np.testing.assert_allclose(np.diff(delta,axis=1),0,atol=1e-6)
        np.testing.assert_allclose(delta,delta.round(),atol=1e-6)
        self.assertGreaterEqual(local.min(),0)
        self.assertLessEqual(local.max(),1)

    def test_packed_colour_and_tangent_are_separate(self):
        im = Image.fromarray(np.array([[[32,96,96,80],[64,160,161,176]]],'u1'))
        self.assertEqual(surface.diffuse(im,'R').getpixel((0,0)),(32,32,32))
        normal,xy = surface.normal_xy(im)
        self.assertEqual(xy,'AG')
        self.assertEqual(normal.getpixel((0,0)),(80,96,0,255))
        self.assertEqual(surface.normal_xy(Image.new('RGBA',(2,2),(133,127,249,255)))[1],'RG')
        self.assertIsNone(surface.normal_xy(Image.new('RGBA',(2,2),(12,22,1,255))))
        palette = Image.new('RGBA',(1,1),(11,25,0,8))
        self.assertEqual(surface.diffuse(palette,'GRA').getpixel((0,0)),(25,11,8))
        with self.assertRaises(ValueError):
            surface.diffuse(im,'GRA')

    def test_ambient_orientation_and_zero_direction(self):
        v = np.array([[-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]],float)
        panes = cabin_light.apertures([(v,None,None,np.array([0,1,2,0,2,3]))])
        values = cabin_light.transfer(np.zeros((2,3)),[[0,1,0],[0,-1,0]],panes)
        self.assertGreater(values[0,0],values[1,0])
        self.assertEqual(values[0,3],255)
        np.testing.assert_array_equal(values[1,:5],[0,0,128,128,128])
        np.testing.assert_array_equal(values[0,5:],values[1,5:])

    def test_coincident_dials_repacked_by_cell(self):
        corners = np.array([[0,0],[1,0],[0,1],[1,1]],float)
        points = np.c_[np.vstack((corners,corners+[2,0])),np.zeros(8)]
        uv = np.vstack((corners,corners+[1,0]))/2
        size = np.array([256,256])
        result = dial_backing.chart_offsets(points,uv,points,uv[::-1].reshape(2,4,2)[:,::-1].reshape(-1,2),size)
        self.assertEqual([e['shift'] for e in result],[[128,0],[-128,0]])
        self.assertIsNone(dial_backing.chart_offsets(points,uv,points+[0,0,1],uv,size))
        self.assertIsNone(dial_backing.chart_offsets(points,uv,points,uv*.5,size))

    def test_mirrored_source_transmission(self):
        plane = np.array([[0,0],[1,0],[1,1],[0,1]],float)
        mask = np.tile(np.array([0,120,255,120,0],'u1'),(2,1))
        im = ground_mask.raster(plane,plane,np.array([0,1,2,0,2,3]),mask)
        self.assertEqual(im.size,(128,256))
        self.assertEqual(im.getpixel((127,50))[0],0)
        self.assertEqual(im.getpixel((0,50))[0],255)
        with self.assertRaises(ValueError):
            ground_mask.raster(plane,plane,np.array([0,1,2]),mask)

    def test_disc_mask_and_fixed_origin(self):
        axles = [(0,0,200,600),(0,0,300,700)]
        for tag,expected in [('FL',[-.8,.3,-1]),('RR',[.95,.35,1])]:
            actual = brake_surfaces.fixed_origin('|GTM_SUSPENSION_'+tag+'|',axles,-1,1,.7,.8)
            np.testing.assert_allclose(actual,expected)
        uv = np.array([[0,0],[1,0],[0,1],[1,1]])
        card = (np.c_[uv,np.zeros(4)],np.tile([0,0,1],(4,1)),uv,np.array([0,1,2,1,3,2]))
        xyz,_,_,indices = brake_surfaces._alpha_card(card,np.array([[255,0],[0,255]]))
        self.assertEqual(indices.size,12)
        np.testing.assert_array_equal(xyz[:,:2].max(0),[1,1])
        with self.assertRaises(ValueError):
            brake_surfaces._alpha_card(card,np.zeros((2,2)))
