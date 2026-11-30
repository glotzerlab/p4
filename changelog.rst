Changelog
=========

The format is based on `Keep a Changelog <http://keepachangelog.com/en/1.1.0/>`_.
This project adheres to `Semantic Versioning <http://semver.org/spec/v2.0.0.html>`_.

Next release
^^^^^^^^^^^^

*Added*

- ``Field.grid_type``, ``Field.from_vtk``, and ``Field.to_vtk``. (__)
- ``System.measure()`` now allows users to prevent the function from reading the data file into memory and returning it as a Field. (#15)

*Changed*

- ``System.measure()`` now writes data to disk rather than keeping it in memory. Several smaller changes accompanied this in ``util/simulation.py``. (#15)
- ``pixi.toml`` is now contained in ``pyproject.toml`` and installation structions are updated accordingly. (#14)

*Deprecated*

*Removed*

*Fixed*

- In ``System.measure()``, providing positions as a list no longer causes an error. (#13)
- ``Field.positions`` no longer sorts unique positions before returning them. (__)
- ``Field.orientations`` no longer sorts unique orientations before returning them. (__)

1.0.2 (2026-10-02)
^^^^^^^^^^^^^^^^^^

*Fixed*

- New HOOMD-blue version releases no longer cause json tests to fail. (#12)

1.0.1 (2026-09-10)
^^^^^^^^^^^^^^^^^^

*Changed*

- Bumped python version from 3.11.x to 3.14.x. (#10)
- Lowered some minimum required package versions in pixi.toml to match pyproject.toml. (#10)
    - ``numpy 2.4.2 --> 2.3.5``
    - ``setuptools 82.0.1 --> 77.0.0``
- Removed ``bump-my-version`` from ``pixi.toml`` (#10)


1.0.0 (2026-09-09)
^^^^^^^^^^^^^^^^^^

*Initial release.*
