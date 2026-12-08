"""The addon's extended skin block: the influences the retail format cannot hold.

The retail skin block binds a vertex to one bone, optionally blended with that
bone's parent by a single weight. There is no index list and no room for a
third bone. Rather than starve a mesh weighted in another tool, the addon keeps
the retail block intact - so the game loads and draws the model - and records
the remaining influences in a block of its own after the animated-object count.

That position is what makes it safe: the retail loader stops reading right
after that count, so the block is inert to the game. The engine never tests
render-flag byte 1 bit 0 either, and that bit survives the engine's duplicate
mask, so it is used as a marker that such a block exists.

Block layout, appended after any pre-existing trailing bytes::

    b"4EXT"
    u8   version (1)
    u16  entry count
    per entry:
        u16  frame index (1-based, the file's frame order)
        u8   LOD count
        per LOD:
            u32  vertex count
            per vertex:
                u8  influence count
                influence count * (u8 group, f32 weight)

A group index is 1-based into that LOD's bone groups, the same numbering the
retail block's ``parent_group`` uses, and a weight is the painted weight as the
author set it - not a remainder. Vertices are listed in the skin block's own
order, so a reader that has parsed the skin runs already knows which vertex
each row belongs to.

A listed vertex takes its owner's weight from the retail block and every other
influence from its row. The retail block's blend towards that owner's partner
is only how the retail game approximates what it cannot read, so a reader must
not add it as well: the row already holds the partner's painted weight. What
the row leaves of one is the mesh frame's share.

The reader is deliberately forgiving: the block is located by its magic and
only accepted when it parses to exactly the end of the tail, so a file whose
trailing bytes merely happen to contain those four letters round-trips
unchanged instead of being misread.
"""

from ...common.binary import BinaryReader, FormatError

MAGIC = b"4EXT"
VERSION = 1


def _entries(frames):
    """``[(1-based frame index, [SkinLOD, ...]), ...]`` for frames with extras."""
    found = []
    for index, frame in enumerate(frames, start=1):
        if frame.skin is None or not frame.skin.lods:
            continue
        if any(lod.extra_influences for lod in frame.skin.lods):
            found.append((index, frame.skin.lods))
    return found


def write_tail(writer, frames):
    """Append the extended block for *frames*; returns whether one was written."""
    entries = _entries(frames)
    if not entries:
        return False

    writer.raw(MAGIC)
    writer.u8(VERSION)
    writer.u16(len(entries))
    for index, lods in entries:
        writer.u16(index)
        writer.u8(len(lods))
        for lod in lods:
            writer.u32(len(lod.extra_influences))
            for influences in lod.extra_influences:
                if len(influences) > 255:
                    raise FormatError(
                        f"frame {index}: {len(influences)} extended joint "
                        f"influences on one vertex, over the block's limit of "
                        f"255.")
                writer.u8(len(influences))
                for group, weight in influences:
                    if not 0 < group <= 255:
                        raise FormatError(
                            f"frame {index}: extended influence names bone "
                            f"group {group}; the numbering is 1-based and "
                            f"must fit in a byte.")
                    writer.u8(group)
                    writer.f32(weight)
    return True


def _parse(data):
    """Entries in *data*, or ``None`` if it is not exactly one whole block."""
    reader = BinaryReader(data, "<extended skin>")
    if reader._take(4) != MAGIC:
        return None
    if reader.u8() != VERSION:
        return None
    entries = {}
    for _ in range(reader.u16()):
        index = reader.u16()
        lods = []
        for _ in range(reader.u8()):
            vertices = []
            for _ in range(reader.u32()):
                vertices.append([(reader.u8(), reader.f32())
                                 for _ in range(reader.u8())])
            lods.append(vertices)
        entries[index] = lods
    if reader.remaining:
        return None
    return entries


def split_tail(trailing):
    """``(trailing without the block, entries or None)``.

    The block is written last, so the search runs backwards and takes the first
    hit that parses to exactly the end. Anything not parseable is left alone.
    """
    start = trailing.rfind(MAGIC)
    while start >= 0:
        entries = _parse(trailing[start:])
        if entries is not None:
            return trailing[:start], entries
        start = trailing.rfind(MAGIC, 0, start)
    return trailing, None


def attach(frames, entries):
    """Put the parsed influences back on the frames they describe."""
    for index, lods in entries.items():
        if not 0 < index <= len(frames):
            continue
        frame = frames[index - 1]
        if frame.skin is None:
            continue
        for lod_index, vertices in enumerate(lods):
            if lod_index >= len(frame.skin.lods):
                break
            frame.skin.lods[lod_index].extra_influences = vertices
