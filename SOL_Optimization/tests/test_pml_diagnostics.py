import pytest
from solopt.comsol_backend.diagnostics import vertical_pml_spec


@pytest.mark.parametrize('dimension,coordinate',[(2,'y'),(3,'z')])
def test_vertical_distances_increase_outward_and_leave_transverse_axes_unstretched(dimension,coordinate):
    specs=vertical_pml_spec(-250e-9,400e-9,200e-9,dimension)
    assert [s['selection'] for s in specs]==['geom1_pmltop_dom','geom1_pmlbottom_dom']
    for s in specs:
        assert s['directions']==1
        assert s['axis']==coordinate
        assert s['thickness_m']==200e-9
    assert specs[0]['distance_at'](400e-9)==pytest.approx(0.)
    assert specs[0]['distance_at'](600e-9)==pytest.approx(200e-9)
    assert specs[1]['distance_at'](-250e-9)==pytest.approx(0.)
    assert specs[1]['distance_at'](-450e-9)==pytest.approx(200e-9)


def test_vertical_pml_rejects_unphysical_geometry():
    with pytest.raises(ValueError):vertical_pml_spec(1.,0.,1.,3)
    with pytest.raises(ValueError):vertical_pml_spec(-1.,1.,0.,3)


def test_expression_interpolation_uses_java_result_lookup_and_preserves_complex_data(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from solopt.comsol_backend.diagnostics import expression_values
    import jpype
    monkeypatch.setattr(jpype,'JArray',lambda *args:lambda v:v)
    class Node:
        def set(self,*args):pass
        def selection(self):return self
        def all(self):pass
        def setInterpolationCoordinates(self,c):self.coords=c
        def getData(self):return [[[.25,.75]]]
        def isComplex(self):return True
        def getImagData(self):return [[[.1,.2]]]
    node=Node()
    class Nodes:
        def tags(self):return []
        def create(self,*args):pass
        def remove(self,*args):pass
    nodes=Nodes()
    # Java feature lists have no __call__; result.numerical(tag) retrieves a feature.
    class Result:
        def numerical(self,tag=None):return nodes if tag is None else node
    model=SimpleNamespace(java=SimpleNamespace(result=lambda:Result()))
    np.testing.assert_allclose(expression_values(model,np.array([[0.,0.],[0.,0.],[.1,.2]]),'pml1.sDist'),[.25+.1j,.75+.2j])
