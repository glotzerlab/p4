# Copyright (c) 2025-2026, The Regents of the University of Michigan
# This file is from the p4 project, released under the BSD 3-Clause License.

from __future__ import annotations
from collections import defaultdict
from inspect import signature
import json
import numbers
import os
from typing import Iterable
import coxeter
import gsd
import hoomd
import numpy as np
import plotly
from copy import copy, deepcopy
from pathlib import Path

import rowan

from .top_level_functions import plot_layout, snapshot_schematic_slice_trace
from . import util
from .version import __version__
from .types import PositionsLike, OrientationsLike, MoiLike


class Body:
    """The names and spatial data for a body's primary and secondary types.
   
    When there are no secondary types, the body represents a single
    particle. When there are secondary types, the body represents a rigid body
    with a central particle (:py:attr:`~p4.body.Body.primary_type`) and one or
    more constituent particles (:py:attr:`~p4.body.Body.secondary_types`).

    Instantiate a body directly using its constructor, or create one by parsing
    existing HOOMD-blue objects using
    :py:meth:`~p4.body.Body.from_hoomd_simulation`,
    :py:meth:`~p4.body.Body.from_hoomd_snapshot`, or
    :py:meth:`~p4.body.Body.from_hoomd_rigid`. Bodies can also be saved to and
    created from JSON files using
    :py:meth:`~p4.body.Body.to_json` and :py:meth:`~p4.body.Body.from_json`.

    Interactively visualize a body using :py:meth:`~p4.body.Body.plot`.

    This class is self-validating: it cannot be instantiated or modified without
    adhering to the :ref:`body-schema`. This rule is enforced by
    :py:meth:`~p4.body.Body.validate`.

    .. note::
        Mass and moment of inertia can be set for the primary type, in the
        corresponding snapshot, but these quantities do not affect the
        fields measured with ``System.measure()``.

    Parameters
    ----------
    primary_type : str
        The name of the primary type.
    secondary_types : list[str], optional
        The names of the secondary types.
    positions_by_type : dict[str, PositionsLike], optional
        A mapping of secondary particle type to positions. A key-value pair must
        be provided for every secondary type.
    orientations_by_type : dict[str, OrientationsLike], optional
        A mapping of secondary particle types to orientation in quaternion form
        (``[w,x,y,z]``). If not provided for some type ``t``, that type's
        orientations default to an array of ``[1,0,0,0]`` quaternions with the
        same length as ``positions_by_type[t]``.
    mass : float, optional
        The mass of the primary type. If not provided, the primary type's mass
        defaults to ``1``. Following HOOMD-blue convention, each secondary type
        has a mass of ``0``.
    moi : MoiLike, optional
        The moment of inertia (MoI) of the primary type, expressed as a vector
        containing the diagonal terms of the full MoI tensor. If not provided,
        the primary type's MoI defaults to ``[1,1,1]``. Following HOOMD-blue
        convention, each secondary type has a MoI of ``[0,0,0]``.


    Example
    -------

    .. code-block:: python
        :caption: A cubic body with primary particle 'A' at the center and secondary particles 'B' at the vertices.

        import p4

        body = p4.Body(
            primary_type="A",
            secondary_types=["B"],
            positions_by_type=dict(
                B=[
                    [-1, -1, -1],
                    [-1, -1,  1],
                    [-1,  1, -1],
                    [-1,  1,  1],
                    [ 1, -1, -1],
                    [ 1, -1,  1],
                    [ 1,  1, -1],
                    [ 1,  1,  1]
                ]
            )
        )
    """
    def __init__(
        self,
        primary_type: str,
        secondary_types: list[str] | None = None,
        positions_by_type: dict[str, PositionsLike] | None = None,
        orientations_by_type: dict[str, OrientationsLike] | None = None,
        mass: float | None = None,
        moi: MoiLike | None = None
    ):
        # Create defaults
        if secondary_types is None:
            secondary_types = []
        if positions_by_type is None:
            positions_by_type = {}
        if orientations_by_type is None:
            orientations_by_type = {}
        if mass is None:
            mass = 1
        if moi is None:
            moi = [1, 1, 1]

        # Ensure things that are supposed to be dicts are in fact dicts before
        # attempting to sanitize them
        if not isinstance(positions_by_type, dict):
            raise TypeError("`positions_by_type` must be a dictionary.")
        if not isinstance(orientations_by_type, dict):
            raise TypeError("`orientations_by_type` must be a dictionary.")
        if not isinstance(mass, numbers.Real):
            raise TypeError("`mass` must be a float.")
        if (
            not isinstance(moi, Iterable)
            or len(moi) != 3
            or not all(isinstance(i, numbers.Real) for i in moi)
        ):
            raise TypeError("`moi` must be an array of 3 floats.")

        # Set instance attributes
        self._primary_type = str(primary_type)
        self._secondary_types = secondary_types
        self._positions_by_type = util.data.sanitize(positions_by_type)
        self._orientations_by_type = util.data.sanitize(orientations_by_type)
        self._mass = float(mass)
        self._moi = [float(i) for i in moi]

        # Validate instance attributes
        self.validate()
        
    def validate(self):
        """Ensure this body adheres to the :ref:`body-schema`."""
        # Ensure primary type is coercable to str
        try:
            _ = str(self.primary_type)
        except:
            raise TypeError("`primary_type` must be a string.")

        # Ensure that all secondary types are coercable to str
        if self.secondary_types:
            try:
                for t in self.secondary_types:
                    _ = str(t)
            except:
                raise TypeError("All secondary type names must be strings.")
        
        # Ensure that all secondary types are unique
        if self.secondary_types:
            unique = []
            for t in self.secondary_types:
                if t not in unique:
                    unique.append(t)
            if len(unique) != len(self.secondary_types):
                raise ValueError("All secondary type names must be unique.")

        # Ensure positions are provided for every secondary type
        if self.secondary_types:
            if not self.positions_by_type:
                positions_by_type = {}
            ts = [
                t
                for t in self.secondary_types
                if t not in self.positions_by_type
            ]
            if ts:
                raise ValueError(
                    f"Missing required key(s) in `positions_by_type`: "
                    + f"'{"', '".join(ts)}'. Positions must be provided for "
                    + "all secondary types."
                )
        
        # Ensure that all positions are 3-vectors
        if self.positions_by_type:
            if any(
                len(p) != 3
                for ps in self.positions_by_type.values()
                for p in ps
            ):
                raise ValueError("All positions must be vectors of length 3.")
        
        # Ensure that for every secondary type, the number of provided
        # orientations matches the number of provided positions
        if (
            self.secondary_types
            and self.positions_by_type
            and self.orientations_by_type
        ):
            ts = [
                t
                for t in self.secondary_types
                if (
                    t in self.orientations_by_type
                    and (
                        len(self.positions_by_type[t])
                        != len(self.orientations_by_type[t])
                    )
                )
            ]
            if ts:
                raise ValueError(
                    "Mismatched numbers of orientations and positions for the "
                    + f"following secondary type(s): '{"', '".join(ts)}'. For "
                    + "every secondary type, the numbers of positions and "
                    + "orientations must be the same."
                )
        
        # Ensure that all orientations are quaternions
        if self.orientations_by_type:
            if any(
                len(o) != 4
                for os in self.orientations_by_type.values() for o in os
            ):
                raise ValueError(
                    "All orientations must be vectors of length 4."
                )
        
        # Ensure that mass is coercable to float
        try:
            _ = float(self.mass)
        except:
            raise TypeError("Mass must be a float.")

        # Ensure that moi is a 3-vector of floats
        if (
            not isinstance(self.moi, Iterable)
            or len(self.moi) != 3
            or not all(isinstance(i, numbers.Real) for i in self.moi)
        ):
            raise ValueError("MoI must be an array of 3 floats.")
        
    # ------------------------------- PROPERTIES -------------------------------

    @property
    def primary_type(self) -> str:
        """The type of the primary particle."""
        return self._primary_type

    @primary_type.setter
    def primary_type(self, value: str):
        """Set the type of the primary particle."""
        original_value = deepcopy(self._primary_type)
        self._primary_type = value
        try:
            self.validate()
        except:
            self._primary_type = original_value
            raise

    @property
    def secondary_types(self) -> list[str]:
        """The types of the secondary particles."""
        return self._secondary_types

    @property
    def positions_by_type(self) -> dict[str, list[list[float]]]:
        """A mapping from secondary types to positions in 3D space."""
        return self._positions_by_type

    @property
    def orientations_by_type(self) -> dict[str, list[list[float]]]:
        """A mapping from secondary types to orientations as quaternions.
        
        If not specified for a type, defaults to an array of ``(1,0,0,0)``
        quaternions.
        """
        return self._orientations_by_type

    @orientations_by_type.setter
    def orientations_by_type(self, value: dict[str, OrientationsLike]):
        """Set a mapping from secondary types to orientations."""
        original_value = deepcopy(self._orientations_by_type)
        self._orientations_by_type = util.data.sanitize(value)
        try:
            self.validate()
        except:
            self._orientations_by_type = original_value
            raise

    @property
    def mass(self) -> float:
        """The mass of the primary type."""
        return self._mass

    @mass.setter
    def mass(self, value: float):
        """Set the mass of the primary type."""
        original_value = deepcopy(self._mass)
        self._mass = float(value)
        try:
            self.validate()
        except:
            self._mass = original_value
            raise

    @property
    def moi(self) -> list[float]:
        """The moment of inertia of the primary type."""
        return self._moi

    @moi.setter
    def moi(self, value: MoiLike):
        """Set the moment of inertia of the primary type."""
        original_value = deepcopy(self._moi)
        self._moi = [float(i) for i in value]

        try:
            self.validate()
        except:
            self._moi = original_value
            raise

    # ------------------------------- OPERATIONS -------------------------------

    def add(
        self,
        name: str,
        positions: PositionsLike,
        orientations: OrientationsLike | None = None,
    ):
        """Add a new secondary particle type.
        
        :meta operation:

        Parameters
        ----------
        name : str
            The name of the secondary type to add.
        positions : list[list[float]]
            The positions for the new secondary type.
        orientations : list[list[float]], optional
            The orientations for the new secondary type.
        """
        if name in self.secondary_types:
            raise ValueError(
                f"The new type is already included in this body's secondary "
                + "types."
            )

        # Create new data structures
        positions_by_type = {name: positions}
        
        if orientations is None:
            orientations_by_type = {}
        else:
            orientations_by_type = {name: orientations}
        
        # Store original data
        original_secondary_types = deepcopy(self._secondary_types)
        original_positions_by_type = deepcopy(self._positions_by_type)
        original_orientations_by_type = deepcopy(self._orientations_by_type)

        # Modify the data
        self._secondary_types.append(name)
        self._positions_by_type.update(util.data.sanitize(positions_by_type))
        self._orientations_by_type.update(
            util.data.sanitize(orientations_by_type)
        )

        # Validate the instance attributes
        try:
            self.validate()
        except:
            self._secondary_types = original_secondary_types
            self._positions_by_type = original_positions_by_type
            self._orientations_by_type = original_orientations_by_type
            raise

    def remove(self, name: str):
        """Remove a secondary particle type.

        :meta operation:
        
        Parameters
        ----------
        name : str
            The name of the secondary type to remove.
        """
        if name not in self.secondary_types:
            raise ValueError(
                f"The type is not included in this body's secondary types."
            )

        del self._secondary_types[self._secondary_types.index(name)]
        del self._positions_by_type[name]
        if name in self._orientations_by_type:
            del self._orientations_by_type[name]

    def update(
        self,
        name: str,
        positions: PositionsLike | None = None,
        orientations: OrientationsLike | None = None,
    ):
        """Update data for a secondary particle type.

        :meta operation:
        
        Parameters
        ----------
        name : str
            The name of the secondary type to update.
        positions : PositionsLike
            The positions for the new secondary type.
        orientations : OrientationsLike, optional
            The orientations for the new secondary type.
        mass : float, optional
            The mass for the new secondary type.
        moi : MoiLike, optional
            The moi for the new secondary type.
        """
        if name not in self.secondary_types:
            raise ValueError(
                f"The type is not included in this body's secondary types."
            )

        # Calculate updated data
        positions_by_type = copy(self._positions_by_type)
        if positions is not None:
            positions_by_type.update({name: positions})

        orientations_by_type = copy(self._orientations_by_type)
        if orientations is not None:
            orientations_by_type.update({name: orientations})

        # Store original data
        original_positions_by_type = deepcopy(self._positions_by_type)
        original_orientations_by_type = deepcopy(self._orientations_by_type)

        # Modify the data
        self._positions_by_type.update(util.data.sanitize(positions_by_type))
        self._orientations_by_type.update(
            util.data.sanitize(orientations_by_type)
        )

        # Validate the instance attributes
        try:
            self.validate()
        except:
            self._positions_by_type = original_positions_by_type
            self._orientations_by_type = original_orientations_by_type
            raise

    # ---------------------------------- FROM ----------------------------------

    @classmethod
    def from_hoomd_simulation(
        cls,
        simulation: hoomd.Simulation,
        include_singles: bool = False
    ) -> list[Body]:
        """Parse a HOOMD-blue `Simulation`_ to create bodies.

        .. _Simulation: https://hoomd-blue.readthedocs.io/en/latest/hoomd/simulation.html

        The returned list contains bodies defined in the simulation's state
        (see :py:meth:`~p4.Body.from_hoomd_snapshot`) and in the rigid
        constraint if there is one (see py:meth:`~p4.Body.from_hoomd_rigid`). If
        the constraint and the state have contradictory body definitions, the
        state takes precedence.

        .. note:

            If the simulation state specifies multiple masses or moments of
            inertia for a single particle type, the first values are used.

        Parameters
        ----------
        simulation : hoomd.Simulation
            The simulation to parse.
        include_singles : bool, default=False
            Whether to include single-particle bodies when parsing the
            simulation.
        """
        if (
            simulation.operations.integrator is None
            or simulation.operations.integrator.rigid is None
        ):
            bodies = cls.from_hoomd_snapshot(
                simulation.state.get_snapshot(),
                include_singles
            )
        
        else:
            bodies_from_rigid = cls.from_hoomd_rigid(
                simulation.operations.integrator.rigid,
                include_singles
            )
            bodies_from_state = cls.from_hoomd_snapshot(
                simulation.state.get_snapshot(),
                include_singles
            )

            # Bodies from state take precedence
            bodies = copy(bodies_from_state)
            for body in bodies_from_rigid:
                if not any(b.primary_type == body.primary_type for b in bodies):
                    bodies.append(body)
        
        if include_singles:
            return bodies
        
        else:
            return [b for b in bodies if b.secondary_types]

    @classmethod
    def from_hoomd_snapshot(
        cls,
        snapshot: hoomd.Snapshot,
        include_singles: bool = False
    ) -> list[Body]:
        """Parse a HOOMD-blue `Snapshot`_ to create one or more bodies.

        .. _Snapshot: https://hoomd-blue.readthedocs.io/en/latest/hoomd/snapshot.html

        Body definitions in a snapshot are encoded in `particles.data`_, an
        array of integers that specify body ids as the indices of central
        particles.

        .. _particles.data: https://gsd.readthedocs.io/en/latest/schema-hoomd.html#chunk-particles-body

        Parameters
        ----------
        snapshot : hoomd.Snapshot
            The snapshot to parse.
        include_singles : bool, default=False
            Whether to include single-particle bodies when parsing the
            simulation.
        """
        Lx, Ly, Lz, xy, xz, yz = snapshot.configuration.box

        pdata = snapshot.particles
        
        bodies = []
        for bodyid in np.unique(pdata.body):
            # -1 indicates single-particle - process it later
            if bodyid == -1:
                continue

            body_indices = np.nonzero(pdata.body == bodyid)[0]
            primary_index = body_indices.min()
            secondary_indices = [i for i in body_indices if i != primary_index]
            
            # Primary particle
            primary_type = pdata.types[pdata.typeid[primary_index]]
            primary_position = pdata.position[primary_index]

            x, y, z = primary_position
            i_x, i_y, i_z = pdata.image[primary_index]
            primary_unwrapped_position = np.array([
                x + (i_x*Lx) + (xy*i_y*Ly) + (xz*i_z*Lz),
                y + (i_y*Ly) + (yz*i_z*Lz),
                z + (i_z*Lz)
            ])
            
            primary_orientation = pdata.orientation[primary_index]
            primary_mass = float(pdata.mass[primary_index])
            primary_moi = pdata.moment_inertia[primary_index].tolist()

            # Only add single particle bodies if singles are included and there
            # isn't already one with the same primary type
            if (
                not secondary_indices
                and include_singles
                and not any(b.primary_type == primary_type for b in bodies)
            ):
                bodies.append(Body(
                    primary_type=primary_type,
                    mass=primary_mass,
                    moi=primary_moi,
                ))
            
            # Only add multi-particle bodies if there isn't already one with the
            # same primary type
            elif not any(b.primary_type == primary_type for b in bodies):
                secondary_types = []
                positions_by_type = defaultdict(list)
                orientations_by_type = defaultdict(list)

                for i in secondary_indices:
                    t = pdata.types[pdata.typeid[i]]
                    if t not in secondary_types:
                        secondary_types.append(t)
                    
                    secondary_position = pdata.position[i]

                    x, y, z = secondary_position
                    i_x, i_y, i_z = pdata.image[i]
                    secondary_unwrapped_position = np.array([
                        x + (i_x*Lx) + (xy*i_y*Ly) + (xz*i_z*Lz),
                        y + (i_y*Ly) + (yz*i_z*Lz),
                        z + (i_z*Lz)
                    ])

                    secondary_unwrapped_unrotated_position = rowan.rotate(
                        q=rowan.conjugate(primary_orientation),
                        v=secondary_unwrapped_position
                    )

                    secondary_unrotated_orientation = rowan.multiply(
                        rowan.conjugate(primary_orientation),
                        pdata.orientation[i]
                    )
                    
                    positions_by_type[t].append(
                        (
                            secondary_unwrapped_unrotated_position
                            - primary_unwrapped_position
                        ).tolist()
                    )
                    orientations_by_type[t].append(
                        secondary_unrotated_orientation.tolist()
                    )

                bodies.append(Body(
                    primary_type=primary_type,
                    secondary_types=secondary_types,
                    positions_by_type=dict(positions_by_type),
                    orientations_by_type=dict(orientations_by_type),
                    mass=primary_mass,
                    moi=primary_moi
                ))
            
        # Particles with bodyid == -1 are all guaranteed to be single particles.
        # For each one, only add it if there isn't already a body with its
        # primary type
        if include_singles:
            single_indices = np.nonzero(pdata.body == -1)[0]

            for i in single_indices:
                primary_type = pdata.types[pdata.typeid[i]]
                primary_mass = float(pdata.mass[i])
                primary_moi = pdata.moment_inertia[i].tolist()

                if not any(b.primary_type == primary_type for b in bodies):
                    bodies.append(Body(
                        primary_type=primary_type,
                        mass=primary_mass,
                        moi=primary_moi,
                    ))

        return bodies

    @classmethod
    def from_hoomd_rigid(
        cls,
        rigid: hoomd.md.constrain.Rigid,
        include_singles: bool = False
    ) -> list[Body]:
        """Parse a HOOMD-blue `rigid constraint`_ to create bodies.

        .. _rigid constraint: https://hoomd-blue.readthedocs.io/en/stable/hoomd/md/constrain/rigid.html
        
        Body definitions in a rigid constraint are encoded in `Rigid.body`_.

        .. _Rigid.body: https://hoomd-blue.readthedocs.io/en/latest/hoomd/md/constrain/rigid.html#hoomd.md.constrain.Rigid.body
        
        Parameters
        ----------
        rigid : hoomd.md.constrain.Rigid
            The constraint that defines rigid bodies.
        include_singles : bool, default=False
            Whether to include single-particle bodies when parsing the rigid
            constraint.
        """
        # Hoomd does not detect nested body definitions until sim.run(), so a
        # check is needed here
        for p_t in rigid.body.keys():
            for k, v in rigid.body.items():
                if v is not None:
                    if (
                        p_t in v["constituent_types"]
                        and rigid.body[p_t] is not None
                    ):
                        raise ValueError("Nested bodies are not supported.")

        def unique(strings):
            """Find unique values in a list of strings."""
            searched = []
            for s in strings:
                if s not in searched:
                    searched.append(s)
            return searched
        
        def data_by_type(types, data):
            """Return a mapping of unique types to their corresponding data."""
            d = {}
            for t in unique(types):
                d[t] = [x for i, x in enumerate(data) if types[i] == t]
            return d
        
        # Construct bodies
        bodies = []
        empty_dict = dict(constituent_types=[], positions=[], orientations=[])
        for p_t in rigid.body.keys():
            if rigid.body[p_t] is not None and rigid.body[p_t] != empty_dict:
                bodies.append(cls(
                    primary_type=p_t,
                    secondary_types=unique(rigid.body[p_t]["constituent_types"]),
                    positions_by_type=data_by_type(
                        rigid.body[p_t]["constituent_types"],
                        [list(p) for p in rigid.body[p_t]["positions"]]
                    ),
                    orientations_by_type=data_by_type(
                        rigid.body[p_t]["constituent_types"],
                        [list(p) for p in rigid.body[p_t]["orientations"]]
                    )
                ))
            elif (
                include_singles
                and (
                    rigid.body[p_t] is None
                    or rigid.body[p_t].to_base() == empty_dict
                )
            ):
                bodies.append(cls(primary_type=p_t))

        return bodies

    @classmethod
    def from_json(
        cls,
        filename: os.PathLike,
        json_path: str = "p4.body"
    ) -> Body:
        """Create a body from JSON.

        A JSON path may be provided to control the location that the body data
        is retrieved from. See :py:meth:`to_json` for an explanation of JSON
        path formatting.

        .. note::
            The internal data structures for the ``Body`` class have native
            JSON analogues, so the JSON representation is
            ``Body.__dict__``.

        Parameters
        ----------
        filename : os.PathLike
            The name or path of the JSON file.
        json_path : str, default='p4.body'
            The location within the JSON file to retrieve the body's
            representation from.
        
        Raises
        ------
        ValueError
            If the JSON file does not have the keys and values required for
            instantiating a Body.
        """
        with open(filename, "r") as f:
            data = json.load(f)

        if json_path == ".":
            data = cls._convert_json_dict(data)            
        
        else:
            current_container = data
            for name in json_path.split("."):
                current_container = current_container[name]
            data = cls._convert_json_dict(current_container)
        
        required_args = [
            "primary_type",
            "secondary_types",
            "positions_by_type",
            "orientations_by_type",
            "mass",
            "moi"
        ]
        for required_arg in required_args:
            if required_arg not in data:
                raise ValueError(
                    f"Required arg {required_arg} not found in '{filename}' "
                    + f"at path '{json_path}'."
                )
        for key in copy(data):
            if key not in required_args:
                del data[key]

        return cls(**data)

    @classmethod
    def _convert_json_dict(cls, json_dict: dict) -> dict:
        """Convert a JSON-compliant dict into an instantiation-ready dict.
        
        NOTE: this apparently useless method is included here for convenience
        in the JSON import method in System. It may be refactored out of
        existence later.
        """
        return json_dict

    @classmethod
    def from_vtk(cls, filename: os.PathLike) -> Body:
        """Create a Body from a VTK file.
        
        The file must be a PolyData VTK file with the extension ``vtp``. It
        must have a (N, 3) point array, a (N, 4) data array of doubles with the
        name "orientation", and a (N,) data array of strings with the name
        "type".

        .. note::
        
            This method requires VTK, which is an optional dependency. For
            installation instructions, see VTK's `documentation`_.
        
        .. _documentation: https://docs.vtk.org/en/latest/index.html

        Parameters
        ----------
        filename : os.PathLike
            The name or path of the output file. The extension must be ``vtp``.

        Raises
        ------
        ImportError
            If a VTK installation is not found.
        ValueError
            If the file extension is not recognized, or any of the required data
            arrays are missing, or if the positions, orientations, and/or types
            violate the Body schema.
        """
        try:
            import vtk
            from vtk.util.numpy_support import vtk_to_numpy
        except ImportError:
            raise ImportError("VTK installation not found.")

        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(filename))
        
        # Attempt to read the file
        try:
            reader.Update()
            vtk_polydata = reader.GetOutput()
        except Exception as e:
            raise ValueError(
                "Malformed VTK file. See traceback for details."
            ) from e

        # Ensure the correct data is present
        if vtk_polydata.GetPoints() is None:
            raise ValueError("Could not parse file. Positions not found.")
        
        if vtk_polydata.GetPointData().GetArray("orientation") is None:
            raise ValueError("Could not parse file. Orientations not found.")

        if vtk_polydata.GetPointData().GetAbstractArray("type") is None:
            raise ValueError("Could not parse file. Types not found.")

        # Move data into numpy arrays
        vtk_points = vtk_polydata.GetPoints()
        vtk_point_data = vtk_polydata.GetPointData()
        vtk_field_data = vtk_polydata.GetFieldData()

        positions = vtk_to_numpy(vtk_points.GetData())
        orientations = vtk_to_numpy(vtk_point_data.GetArray("orientation"))
        types = [
            vtk_point_data.GetAbstractArray("type").GetValue(i)
            for i in range(len(positions))
        ]

        mass = None
        if bool(vtk_field_data.HasArray("mass")):
            mass = vtk_to_numpy(vtk_field_data.GetArray("mass"))[0]

        moi = None
        if bool(vtk_field_data.HasArray("moi")):
            moi = vtk_to_numpy(vtk_field_data.GetArray("moi"))
        
        # Ensure the first position, orientation, and type meet the requirements
        # for the primary type
        if (
            all(positions[0] == np.array([0, 0, 0], dtype=float))
            and all(orientations[0] == np.array([1, 0, 0, 0], dtype=float))
            and types.count(types[0]) == 1
        ):
            primary_type = types[0]
            
            types = types[1:]
            positions = positions[1:, :]
            orientations = orientations[1:, :]
        
        else:
            raise ValueError(
                "Could not identify primary type. Ensure that the first "
                + "position is at [0, 0, 0], the first orientation is "
                + "[1, 0, 0, 0], and the first type only occurs once."
            )

        # Format data into Body kwargs
        kwargs = dict(
            primary_type=str(primary_type),
            secondary_types=[],
            positions_by_type={},
            orientations_by_type={},
            mass=mass,
            moi=moi,
        )

        for name in np.unique(types):
            if name != primary_type:
                kwargs["secondary_types"].append(str(name))
                kwargs["positions_by_type"][str(name)] = [
                    p for p, t in zip(positions, types) if t == name
                ]
                kwargs["orientations_by_type"][str(name)] = [
                    o for o, t in zip(orientations, types) if t == name
                ]

        # Return the instantiated Body
        return cls(**kwargs)
        
    # ----------------------------------- TO -----------------------------------

    def to_hoomd_rigid(
        self,
        rigid: hoomd.md.constrain.Rigid | None = None,
    ) -> hoomd.md.constrain.Rigid:
        """Convert the body to a HOOMD-blue `rigid constraint`_.

        An existing rigid constraint may be passed to this method, in which case
        this body is merely added to it.

        .. _rigid constraint: https://hoomd-blue.readthedocs.io/en/stable/hoomd/md/constrain/rigid.html

        Parameters
        ----------
        rigid : hoomd.md.constrain.Rigid, optional
            An existing constraint instance to use. If not provided, a new one
            is created.
        """
        types = []
        positions = []
        orientations = []

        for t in self.secondary_types:
            types.extend([t for _ in self.positions_by_type[t]])
            positions.extend(self.positions_by_type[t])
            orientations.extend(
                self.orientations_by_type.get(
                    t,
                    [[1, 0, 0, 0] for _ in self.positions_by_type[t]]
                )
            )

        if rigid is None:
            rigid = hoomd.md.constrain.Rigid()

        rigid.body[self.primary_type] = {
            "constituent_types": types,
            "positions": positions,
            "orientations": orientations
        }

        return rigid

    def to_hoomd_snapshot(self) -> hoomd.Snapshot:
        """Export the body to a HOOMD-blue `Snapshot`_.
        
        .. _Snapshot: https://hoomd-blue.readthedocs.io/en/latest/hoomd/snapshot.html
        """
        frame = gsd.hoomd.Frame()
        
        types = [self.primary_type] + self.secondary_types
        typeids = [0]
        positions = np.array([[0, 0, 0]], dtype=np.float32)
        orientations = np.array([[1, 0, 0, 0]], dtype=np.float32)
        masses = [self.mass]
        mois = np.array([self.moi], dtype=np.float32)
        bodyids = [0] if self.secondary_types else [-1]

        for t, ps in self.positions_by_type.items():
            os = self.orientations_by_type.get(t, [[1, 0, 0, 0] for _ in ps])
            mass = 0
            moi = [0, 0, 0]
            tid = types.index(t)

            typeids.extend([tid for _ in ps])
            positions = np.vstack((positions, ps))
            orientations = np.vstack((orientations, os))
            masses.extend([mass for _ in ps])
            mois = np.vstack((mois, [moi for _ in ps]))
            bodyids.extend([0 for _ in ps])

        frame.configuration.box = [
            3*max(np.abs(positions[:,0].max()), np.abs(positions[:,0].min())+1),
            3*max(np.abs(positions[:,1].max()), np.abs(positions[:,1].min())+1),
            3*max(np.abs(positions[:,2].max()), np.abs(positions[:,2].min())+1),
            0.0,
            0.0,
            0.0
        ]
        frame.particles.N = positions.shape[0]
        frame.particles.types = types
        frame.particles.typeid = typeids
        frame.particles.position = positions
        frame.particles.orientation = orientations
        frame.particles.mass = masses
        frame.particles.moment_inertia = mois
        frame.particles.body = bodyids

        return hoomd.Snapshot.from_gsd_frame(
            gsd_snap=frame,
            communicator=hoomd.communicator.Communicator()
        )

    def to_gsd(
        self,
        filename: os.PathLike,
        type_shapes: dict | None = None
    ):
        """Export the body to GSD.
        
        The exported GSD file has a single frame with the body centered on
        the origin.

        .. _shapes module: https://coxeter.readthedocs.io/en/latest/package-shapes.html

        Parameters
        ----------
        filename : os.PathLike
            The name or path of the GSD file.
        type_shapes: dict[str, coxeter.shapes], optional
            If provided, encodes geometry for provided particle types. Specify
            a geometry using Coxeter's `shapes module`_.
        """
        snapshot = self.to_hoomd_snapshot()

        frame = util.simulation.snapshot_to_frame(snapshot)

        if type_shapes:
            gsd_shape_specs = []
            for t in frame.particles.types:
                s = type_shapes.get(t)
                accepted_types = (
                    coxeter.shapes.Sphere,
                    coxeter.shapes.Ellipsoid,
                    coxeter.shapes.Polygon,
                    coxeter.shapes.Polyhedron,
                )
                if isinstance(s, (accepted_types)):
                    gsd_shape_specs.append(s.gsd_shape_spec)
                else:
                    gsd_shape_specs.append({})

            frame.particles.type_shapes = gsd_shape_specs

        with gsd.hoomd.open(filename, "w") as f:
            f.append(frame)

    def to_json(
        self,
        filename: os.PathLike,
        json_path: str = "p4.body",
        indent: str | int | None = None
    ):
        """Export the body to JSON.
        
        If ``filename`` points to an existing file, a JSON path may be provided
        to ensure the body data does not clash with existing data in the file.

        A JSON path that looks like ``'a.b.c'`` represents the following
        location:

        .. code-block::

            <root>
            └─ a
               └─ b
                  └─ c
                     └─ <data will go here>

        If the path specifies a location that already contains data, the
        contents of that location may be overwritten.

        .. note::
            The internal data structures for the ``Body`` class have native
            JSON analogues, so the JSON representation is
            ``Body.__dict__``.
                     
        Parameters
        ----------
        filename : os.PathLike
            The name or path of the JSON file.
        json_path : str or None, default='p4.body'
            The location within the JSON file to put the body's representation
            in. Only used if ``filename`` already exists. If ``'.'`` is
            provided, then the representation is placed at the root level.
        indent : str or int, optional
            The string or number of spaces to use when indenting newlines in the
            JSON file. If not provided, there are no newlines.
        """
        path = Path(filename)
        data = self.to_dict()
        data["p4_version"] = __version__

        if not path.exists():
            path.touch()
            existing_data = {}
        else:
            with open(path, "r") as f:
                existing_data = json.load(f)
            
        if json_path == ".":
            for k, v in data.items():
                existing_data[k] = v
        
        else:
            names = json_path.split(".")
            current_container = existing_data
            for i, name in enumerate(names):
                if name not in current_container:
                    current_container[name] = {}
                if i < (len(names) - 1):
                    current_container = current_container[name]
                else:
                    # try to write alongside existing data if possible...
                    if isinstance(current_container[name], dict):
                        current_container[name].update(data)
                    elif isinstance(current_container[name], list):
                        current_container[name].append(data)
                    # ... and insert or overwrite if not
                    else:
                        current_container[name] = data

        with open(path, "w") as f:
            json.dump(existing_data, f, indent=indent)

    def to_dict(self) -> dict:
        """Return a JSON-compliant dictionary representing this body."""
        return dict(
            primary_type=self.primary_type,
            secondary_types=self.secondary_types,
            positions_by_type=self.positions_by_type,
            orientations_by_type=self.orientations_by_type,
            mass=self.mass,
            moi=self.moi
        )

    def to_vtk(self, filename: os.PathLike):
        """Save this Body to a VTK file.

        Save bodies to VTK to visualize them together with large fields saved
        using :py:meth:`~p4.field.Field.to_vtk`. VTK files can be opened in
        graphical applications such as `Paraview`_ and `TomViz`_, or Python
        packages such as `Pyvista`_.

        .. _Paraview: https://www.paraview.org/
        .. _TomViz: https://tomviz.org/
        .. _Pyvista: https://docs.pyvista.org/

        .. note::

            This method requires VTK, which is an optional dependency. For
            installation instructions, see VTK's `documentation`_.
        
        .. _documentation: https://docs.vtk.org/en/latest/index.html
        
        In the output file, orientations are stored in two formats:
        1) quaternions and 2) orientation vectors that point in the direction of
        the rotated particle's local x axis. The second format is useful for
        mapping particles to orientable glyphs in Paraview or other VTK
        visualization software.
        
        Parameters
        ----------
        filename : os.PathLike
            The name or path of the output file. The extension must be ``vtp``.

        Raises
        ------
        ImportError
            If a VTK installation is not found.
        ValueError
            If the file extension is not recognized.
        """
        # Ensure VTK is importable
        try:
            import vtk
            from vtk.util.numpy_support import numpy_to_vtk
        except ImportError:
            raise ImportError("VTK installation not found.")

        # Ensure a valid extension is provided
        extension = str(filename).rsplit(".")[-1].lower()
        if extension != "vtp":
            raise ValueError(
                "File extension not recognized. Only vtp files are allowed."
            )

        # Build numpy data arrays
        type_to_id = {
            name: i
            for i, name in enumerate([self.primary_type] + self.secondary_types)
        }

        positions = [[0, 0, 0]]
        orientations = [[1, 0, 0, 0]]
        types = [self.primary_type]
        typeids = [0]

        for t in self.secondary_types:
            n_type = len(self.positions_by_type[t])
            positions.extend(self.positions_by_type[t])
            orientations.extend(
                self.orientations_by_type.get(t, [[1, 0, 0, 0]] * n_type)
            )
            types.extend([t] * n_type)
            typeids.extend([type_to_id[t]] * n_type)

        positions = np.asarray(positions, dtype=float)
        orientations = np.asarray(orientations, dtype=float)
        typeids = np.asarray(typeids, dtype=int)

        # Move particle data into a VTK polydata container
        #   Note: Paraview and other VTK viewers may require orientation in
        #         the format of a 3-vector pointing in the direction of the
        #         rotated object's local x axis. In the output file,
        #         the array "orientation" stores orientations in this format,
        #         while the array "quaternion" stores the quaternions.
        vtk_polydata = vtk.vtkPolyData()

        vtk_points = vtk.vtkPoints()
        vtk_positions = numpy_to_vtk(positions, deep=True)
        vtk_positions.SetName("position")
        vtk_points.SetData(vtk_positions)
        vtk_polydata.SetPoints(vtk_points)

        vtk_orientations = numpy_to_vtk(orientations, deep=True)
        vtk_orientations.SetName("orientation")
        vtk_polydata.GetPointData().AddArray(vtk_orientations)

        vtk_glyph_orientations = numpy_to_vtk(
            rowan.rotate(orientations, [1,0,0]),
            deep=True
        )
        vtk_glyph_orientations.SetName("glyph_orientation")
        vtk_polydata.GetPointData().AddArray(vtk_glyph_orientations)

        vtk_types = vtk.vtkStringArray()
        vtk_types.SetName("type")
        for name in types:
            vtk_types.InsertNextValue(name)
        vtk_polydata.GetPointData().AddArray(vtk_types)

        vtk_typeids = numpy_to_vtk(typeids, deep=True)
        vtk_typeids.SetName("typeid")
        vtk_polydata.GetPointData().AddArray(vtk_typeids)

        # Vertex cells are useful for displaying particles without glyphing
        vtk_cells = vtk.vtkCellArray()
        for i in range(len(positions)):
            vtk_cells.InsertNextCell(1)
            vtk_cells.InsertCellPoint(i)
        vtk_polydata.SetVerts(vtk_cells)

        # Add mass and moi if different from default
        if self.mass != 1:
            vtk_mass = numpy_to_vtk(self.mass)
            vtk_mass.SetName("mass")
            vtk_polydata.GetFieldData().AddArray(vtk_mass)
        
        if self.moi != [1.0, 1.0, 1.0]:
            vtk_moi = numpy_to_vtk(self.moi)
            vtk_moi.SetName("moi")
            vtk_polydata.GetFieldData().AddArray(vtk_moi)

        # Write the file
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(filename)
        writer.SetInputData(vtk_polydata)
        writer.Write()

    # -------------------------------- PLOTTING --------------------------------

    def plot(
        self,
        type_shapes: dict[str, coxeter.shapes.Polyhedron] | None = None,
        type_styles: dict[str, dict] | None = None,
        ignore_types: list[str] | None = None,
        slice: dict[str, float] | None = None,
        schematic_slice: bool = False,
        **kwargs
    ) -> tuple[plotly.graph_objects.Figure, list]:
        """Interactively plot the body using `Plotly`_.

        Slicing is supported along the X, Y, and Z axes via the ``slice``
        parameter. A slice along one axis (``slice={"x": 1}``) is 2D, while a
        slice along two axes (``slice={"x": 1, "y": 1}``) is 1D.

        Shapes and styles may be specified for specific types. A shape must be
        specified as a `Coxeter Polyhedron`_. A style must specified as a
        dictionary which may have the following keys and values:

        * **color** [``str``] - The symbol's color. Plotly accepts color strings
          in `standard HTML/CSS formats`_ (for example, `rgb`_), as well as
          `many named colors`_.
        
        * **opacity** [``float`` 0 to 1] - The symbol's opacity.
        
        * **size** [``float`` > 0] - The symbol's size. When the type is
          represented by a point, this corresponds to the symbol's ``size``
          attribute (see Plotly docs for `2D`_ and `3D`_). When the type is
          represented by a line, this setting corresponds to the line's
          ``width`` `attribute`_. When the type is represented by a polygon or
          polyhedron, this setting is ignored.

        .. _Plotly: https://plotly.com/
        .. _Coxeter Polyhedron: https://coxeter.readthedocs.io/en/latest/package-shapes.html#coxeter.shapes.Polyhedron
        .. _standard HTML/CSS formats: https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/color
        .. _rgb: https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Values/color_value/rgb
        .. _many named colors: https://plotly.com/python/css-colors/
        .. _2d: https://plotly.com/python/reference/scatter/#scatter-marker-size
        .. _3d: https://plotly.com/python/reference/scatter3d/#scatter3d-marker-size
        .. _attribute: https://plotly.com/python/reference/scatter/#scatter-line-width

        Parameters
        ----------
        type_shapes : dict, optional
            A mapping from particle type name to shape. If no shape is provided
            for a type, it will be plotted as a sphere.
        type_styles : dict, optional
            A mapping from particle type name to style, where style is given as
            a dictionary which may have the keys 'color', 'opacity', and 'size'.
            See above for more information.
        ignore_types : list[str], optional
            The names of the particle types to exclude from the plot.
        slice : dict, optional
            Axes and positions along which to slice. Keys are limited to 'x',
            'y', and 'z'. There can be at most two keys.
        schematic_slice : bool, default=False
            If True, the slice is shown schematically in a 3D view. A 2D slice
            appears like a plane intersecting with the body, while a 1D slice
            appears like a line intersecting with the body.
        **kwargs
            Other keyword arguments are passed to the following functions:

            * :py:func:`p4.plot_layout`
            * :py:func:`p4.snapshot_schematic_slice_trace`
        
        Returns
        -------
        figure, traces
            The plotly figure and its associated traces.
        """
        # Set defaults
        if not type_shapes:
            type_shapes = {}
        if not type_styles:
            type_styles = {}
        if not ignore_types:
            ignore_types = []
        if not slice:
            slice = {}

        default_colors = util.colors.WONG_COLORS

        # Calculate snapshot
        snapshot = self.to_hoomd_snapshot()

        # Construct the figure type-by-type
        figure = plotly.graph_objects.Figure()
        
        if len(slice) == 0 or schematic_slice:
            traces = util.plotting.snapshot_3D_traces(
                snapshot=snapshot,
                type_shapes=type_shapes,
                type_styles=type_styles,
                ignore_types=ignore_types,
                default_colors=default_colors
            )

            if schematic_slice:
                allowed_kwarg_names = (
                    signature(snapshot_schematic_slice_trace)
                        .parameters
                        .keys()
                )
                schematic_slice_kwargs = {
                    k: v for k, v in kwargs.items() if k in allowed_kwarg_names
                }
                traces.append(
                    snapshot_schematic_slice_trace(
                        snapshot=snapshot,
                        type_shapes=type_shapes,
                        slice=slice,
                        **schematic_slice_kwargs
                    )
                )
        
        elif len(slice) == 1 and not schematic_slice:
            traces = util.plotting.snapshot_2D_traces(
                snapshot=snapshot,
                slice=slice,
                type_shapes=type_shapes,
                type_styles=type_styles,
                ignore_types=ignore_types,
                default_colors=default_colors
            )
        
        elif len(slice) == 2 and not schematic_slice:
            traces = util.plotting.snapshot_1D_traces(
                snapshot=snapshot,
                slice=slice,
                type_shapes=type_shapes,
                type_styles=type_styles,
                ignore_types=ignore_types,
                default_colors=default_colors
            )

        for trace in traces:
            if trace is not None:
                figure.add_trace(trace)

        # Style the plot
        allowed_kwarg_names = signature(plot_layout).parameters.keys()
        layout_kwargs = {
            k: v for k, v in kwargs.items() if k in allowed_kwarg_names
        }
        if "show_grid" not in layout_kwargs:
            layout_kwargs["show_grid"] = True
        layout = plot_layout(
            slice=slice if not schematic_slice else {},
            **layout_kwargs
        )
        figure.update_layout(layout)

        return figure, traces

    # --------------------------------- OTHER ----------------------------------

    def _is_rigid(self, interactions: list["Interaction"]) -> bool:
        """Whether the body must represent a rigid body for some interactions.
        
        If any of the interactions specify a non-zero ``r_cut`` for any of the
        body's secondary types, then the body must be rigid.

        Parameters
        ----------
        interactions : list[Interaction]
            The interactions to check over.
        """
        common_single_types = any(
            t in self.secondary_types
            for interaction in interactions
            for t in interaction._interacting_types("single")
        )
        common_pair_types = any(
            p[0] in self.secondary_types or p[1] in self.secondary_types
            for interaction in interactions
            for p in interaction._interacting_types("pair")
        )
        nonzero_default_r_cut = any(
            (
                (
                    len(self.secondary_types) > 0
                    and interaction.default_params["r_cut"] > 0
                ) or interaction.initial_args.get("default_r_cut", 0) > 0
            )
            for interaction in interactions
        )
        return common_single_types or common_pair_types or nonzero_default_r_cut

    def __eq__(self, other) -> bool:
        """Bodies are equal if their properties are equal or equivalent."""
        primary_same = self.primary_type == other.primary_type
        if not primary_same:
            return False
        
        secondary_same = self.secondary_types == other.secondary_types
        if not secondary_same:
            return False
        
        positions_same = self.positions_by_type == other.positions_by_type
        if not positions_same:
            return False

        orientations_same = (
            self.orientations_by_type == other.orientations_by_type
        )

        orientations_missing_from_self = (
            set(other.orientations_by_type) - set(self.orientations_by_type)
        )
        orientations_missing_from_other = (
            set(self.orientations_by_type) - set(other.orientations_by_type)
        )
        common_types = set(self.orientations_by_type).intersection(
            set(other.orientations_by_type)
        )
        orientations_equivalent = (
            all(
                self.orientations_by_type[t] == other.orientations_by_type[t]
                for t in common_types
            )
            and
            all(
                all(list(o) == [1,0,0,0] for o in other.orientations_by_type[t])
                for t in orientations_missing_from_self
            )
            and
            all(
                all(list(o) == [1,0,0,0] for o in self.orientations_by_type[t])
                for t in orientations_missing_from_other
            )
        )

        masses_same = self.mass == other.mass

        moi_same = self.moi == other.moi

        return (
            primary_same and secondary_same and positions_same
            and masses_same and moi_same
            and (orientations_same or orientations_equivalent)
        )
    
    def __repr__(self) -> str:
        return (
            "Body ("
            + f"\n\tprimary_type='{self.primary_type}',"
            + f"\n\tsecondary_types={self.secondary_types},"
            + f"\n\tpositions_by_type={self.positions_by_type},"
            + f"\n\torientations_by_type={self.orientations_by_type},"
            + f"\n\tmass={self.mass},"
            + f"\n\tmoi={self.moi},"
            + "\n)"
        )
