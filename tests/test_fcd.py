"""The FCD parser reads SUMO's --fcd-output format."""
from itsbench.reports import load_fcd

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<fcd-export>
    <timestep time="0.00">
        <vehicle id="a" x="10.00" y="20.00" angle="90.00" type="DEFAULT_VEHTYPE" speed="5.00" pos="5.10" lane="e1_0" slope="0.00"/>
    </timestep>
    <timestep time="0.50">
        <vehicle id="a" x="12.50" y="20.00" angle="90.00" type="DEFAULT_VEHTYPE" speed="5.00" pos="7.60" lane="e1_0" slope="0.00"/>
    </timestep>
    <timestep time="1.00">
        <vehicle id="a" x="15.00" y="20.00" angle="90.00" type="DEFAULT_VEHTYPE" speed="5.00" pos="10.10" lane="e1_0" slope="0.00"/>
        <vehicle id="b" x="0.00" y="0.00" angle="0.00" type="DEFAULT_VEHTYPE" speed="0.00" pos="0.00" lane="e2_0" slope="0.00"/>
    </timestep>
</fcd-export>
"""


def test_load_fcd(tmp_path):
    p = tmp_path / "fcd.xml"
    p.write_text(SAMPLE)
    df = load_fcd(str(p), step_s=1.0)
    assert len(df) == 3                      # the 0.5 s step is skipped
    assert set(df.vid) == {0, 1}
    row = df[(df.t == 1.0) & (df.speed == 5.0)].iloc[0]
    assert (row.x, row.y, row.angle) == (15.0, 20.0, 90.0)
