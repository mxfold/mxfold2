# Pairing modified nucleosides

Use `--use-fp` or `--use-extended-vocab` with a matching model to enable
modified pairing in the Zuker and LinFold backends. These flags also enable
the rules for the standalone Turner model. Select the dictionary before
constructing the model. The default dictionary uses MODOMICS codes.
`--modchar-vienna-compat` selects a smaller code set with different meanings
for some symbols.

## Candidate pairs

The [nucleoside dictionary](../mxfold2/nucleosides.py) defines the parent
(`origin`) and the permitted standard partners (`pairedwith`) of each code.
Only A, C, G and U are case-insensitive. In the default dictionary `L` and
`l` represent different molecules, and `T` denotes 5-methyluridine.
For DNA-style input, `--convert-t-to-u` converts T/t during file loading.

| Input | Rule |
| --- | --- |
| Two standard bases | Allow AU, GC, GU and their reverses. |
| Modification X and standard base b | Require b in X's `pairedwith`. An empty list blocks all standard partners. |
| Modifications X and Y | Require Y's parent in X's `pairedwith` **and** X's parent in Y's `pairedwith`. |

For example, Cm (`B`) accepts G and m²G (`L`) accepts C, so B–L is
eligible. Cm also accepts the parent of m¹G (`K`), but K has no permitted
partners, so B–K is excluded. Sequence constraints and loop length limits
can further restrict these candidates.

The Python table contains direct rules. [C++](../mxfold2/src/fold/fold.cpp)
checks the two single-modification rules on demand. An explicit pair-specific
override in the native interface takes precedence. An explicit denial in
either direction wins if the two entries disagree.

## Turner terms

[Turner scoring](../mxfold2/src/param/turner.cpp) uses a pair's oriented
parent type whenever it is AU, UA, GC, CG, GU or UG. For an eligible pair
whose parents do not have a standard type, it computes two scores. Each
retains one parent at its original position and uses its Watson–Crick
complement at the other position.

| Input | Parents | Types and weights |
| --- | --- | --- |
| m⁶A–Ψ | A–U | AU |
| m²G–U | G–U | GU |
| I–C | A–C | ½ AU + ½ GC |
| C–I | C–A | ½ CG + ½ UA |
| Ψ–U | U–U | ½ UA + ½ AU |

The mean applies to energy contributions. When a term depends on two
ambiguous pairs, all four combinations have weight ¼. Traceback distributes
the parameter counts with the same weights. The neural score is unchanged
by this averaging. This is an approximation for missing Turner parameters.
It does not determine which pairs are eligible.

To run the [regression tests](../tests/test_modified_pairing.py) after
rebuilding the native extension, use
`python -m unittest discover -s tests -p test_modified_pairing.py`.
