"""Check that Bruker scan names follow renames made in ParaVision.

ParaVision keeps the original name in ``ACQ_scan_name`` of ``acqp`` and
writes a rename only to the study's ``ScanProgram.scanProgram``. The scan
is the synthetic FLASH series of ``synthetic_flash_scan`` (``acqp`` name
``<synthetic>``), copied to experiment number 18 of a synthetic study; the
scan program below is a cut-down copy of the structure ParaVision 7 writes,
with invented names.
"""

import logging
import shutil

import pytest

from hypermri.vendors.bruker import BrukerHandler, scan_program_name

SCAN_PROGRAM = """<de.bruker.mri.entities.scanprogram.StudyScanProgramEntity>
  <displayName>ScanProgram</displayName>
  <instructionEntities>
{entries}
  </instructionEntities>
</de.bruker.mri.entities.scanprogram.StudyScanProgramEntity>
"""

ENTRY = """    <de.bruker.mri.entities.scanprogram.ScanInstructionEntity>
      <displayName>{name}</displayName>
      <index>0</index>
      <expno>{expno}</expno>
      <scanInstructionProtocolEntity>
        <displayName>FLASH</displayName>
        <method>##$Method=&lt;Bruker:FLASH&gt;</method>
      </scanInstructionProtocolEntity>
    </de.bruker.mri.entities.scanprogram.ScanInstructionEntity>"""


@pytest.fixture
def scan(synthetic_flash_scan, tmp_path):
    """Return experiment folder 18 of a synthetic study."""
    scan_dir = tmp_path / "study" / "18"
    shutil.copytree(synthetic_flash_scan, scan_dir)
    return scan_dir


def _write_program(scan_dir, names):
    entries = "\n".join(
        ENTRY.format(name=name, expno=expno) for expno, name in names.items()
    )
    (scan_dir.parent / "ScanProgram.scanProgram").write_text(
        SCAN_PROGRAM.format(entries=entries)
    )


def test_renamed_scan_takes_its_name_from_the_scan_program(scan):
    _write_program(scan, {17: "Other (E17)", 18: "Renamed scan (E18)"})

    handler = BrukerHandler(scan)

    assert handler.scan_name == "Renamed scan (E18)"
    assert str(handler) == "Renamed scan (E18)"
    # The protocol name nested in the entry is not the scan name.
    assert scan_program_name(scan.parent / "17") == "Other (E17)"


@pytest.mark.parametrize("program", [None, {17: "Other (E17)"}])
def test_scan_without_scan_program_entry_keeps_the_acqp_name(scan, program):
    if program is not None:
        _write_program(scan, program)

    assert BrukerHandler(scan).scan_name == "synthetic"


def test_unreadable_scan_program_falls_back_with_a_warning(scan, caplog):
    (scan.parent / "ScanProgram.scanProgram").write_text("<unclosed>")

    assert BrukerHandler(scan).scan_name == "synthetic"
    with caplog.at_level(logging.WARNING, logger="hypermri.vendors.bruker"):
        assert scan_program_name(scan) is None
    assert "ScanProgram.scanProgram cannot be parsed" in caplog.text


def test_changed_scan_program_is_parsed_again(scan):
    _write_program(scan, {18: "First (E18)"})
    assert scan_program_name(scan) == "First (E18)"

    _write_program(scan, {18: "Second, longer name (E18)"})

    assert scan_program_name(scan) == "Second, longer name (E18)"


def test_folder_that_is_not_an_experiment_number_has_no_program_name(tmp_path):
    assert scan_program_name(tmp_path / "scan") is None
