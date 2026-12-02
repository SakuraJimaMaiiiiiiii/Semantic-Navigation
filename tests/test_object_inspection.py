import ast
from pathlib import Path
import unittest

import numpy as np
from navigation.object_inspection import ObjectInspectionMemory
from test_vehicle_inspection import car, grid


class LandmarkInspectionTests(unittest.TestCase):
    def test_focus_uses_latest_connection_region_without_old_task_state(self):
        record = car(connection_targets=[
            dict(min=[8.,0.,0.],max=[10.,2.,2.],last_seen=9.),
            dict(min=[2.,0.,0.],max=[4.,2.,2.],last_seen=10.)])
        np.testing.assert_allclose(ObjectInspectionMemory.focus(record),[1.5,.5,.25])

    def test_visibility_requires_known_unobstructed_space_before_landmark(self):
        record = car('exit_sign_01', class_name='exit sign',
                     bbox_3d={'min':[-.1,-.3,-2.4], 'max':[.1,.3,-2.1]})
        current = np.array([4.,0.,-1.5])
        g = grid()
        self.assertTrue(ObjectInspectionMemory._visible(g,current,record['bbox_3d']))
        cell=g.cell(np.array([2.,0.,-1.5]))
        g.known.remove(cell)
        self.assertFalse(ObjectInspectionMemory._visible(g,current,record['bbox_3d']))
        g.known.add(cell);g.occupied.add(cell)
        self.assertFalse(ObjectInspectionMemory._visible(g,current,record['bbox_3d']))

    def test_extinguisher_alias_is_not_cabinet(self):
        tree = ast.parse(Path('mapping/semantic_instance_mapper.py').read_text())
        method = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'canonical_semantic_class_name')
        aliases = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name.endswith('ALIASES'):
                    try:
                        aliases[name] = ast.literal_eval(node.value)
                    except ValueError:
                        aliases[name] = ()
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])), '<canonical>', 'exec'), aliases)
        canonical = aliases['canonical_semantic_class_name']
        self.assertEqual(canonical('portable fire extinguisher'), 'fire extinguisher')
        self.assertEqual(canonical('wall mounted fire extinguisher'), 'fire extinguisher')
        self.assertEqual(canonical('fire hose cabinet'), 'fire cabinet')
