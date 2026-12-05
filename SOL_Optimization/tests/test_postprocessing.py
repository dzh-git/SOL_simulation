from copy import deepcopy
from pathlib import Path
import pytest
from solopt.configuration import load_config


def config():
    return load_config(Path(__file__).parents[1]/'configs/local_validation.json')


def test_saved_nearfield_accepts_new_target_but_rejects_new_material():
    from solopt.postprocessing import validate_source_contract
    source = config()
    target = deepcopy(source)
    target['target']['focal_depth_um'] = 2.
    validate_source_contract(source,target)
    target['physics']['substrate_n'] += .01
    with pytest.raises(ValueError,match='physics'):
        validate_source_contract(source,target)


def test_saved_nearfield_rejects_changed_aperture_and_extraction():
    from solopt.postprocessing import validate_source_contract
    source = config()
    changed = deepcopy(source)
    changed['geometry']['period_um'] = .4
    with pytest.raises(ValueError,match='geometry'):
        validate_source_contract(source,changed)
    changed = deepcopy(source)
    changed['comsol']['extraction_depth_nm'] += 10.
    with pytest.raises(ValueError,match='extraction'):
        validate_source_contract(source,changed)


def test_cli_propagation_requires_explicit_saved_source(capsys):
    from solopt.cli import main
    with pytest.raises(SystemExit) as caught:
        main(['propagate'])
    assert caught.value.code == 2
    assert '--nearfield' in capsys.readouterr().err


def test_design_interface_writes_reusable_configuration(tmp_path):
    from solopt.cli import main
    from solopt.configuration import response_signature, target_signature
    source=Path(__file__).parents[1]/'configs/local_validation.json'
    output=tmp_path/'new.json'
    assert main(['configure','--config',str(source),'--output',str(output),
                 '--focal-depth-um','2.5','--cell-width-nm','80']) == 0
    changed=load_config(output)
    assert changed['target']['focal_depth_um'] == 2.5
    assert changed['geometry']['cell_width_nm'] == 80
    assert response_signature(changed) != response_signature(config())
    with pytest.raises(FileExistsError):
        main(['configure','--config',str(source),'--output',str(output)])
