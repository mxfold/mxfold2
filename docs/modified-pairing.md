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

## Which partners belong in the dictionary?

`pairedwith` models Watson–Crick and GU wobble pairs in RNA secondary
structure, including close analogues with a modified pairing face. A partner
is a candidate, with its stability determined during scoring. Neither a cWW
annotation alone nor a contact in a tRNA loop or the ribosomal decoding
centre establishes a general stem rule. For instance, the dictionary excludes
GA and Ψ–U even though [Ψ–U has been observed in duplexes](https://pubmed.ncbi.nlm.nih.gov/24369424/).

The default is to keep the parent's partners when the required hydrogen
bond donors and acceptors remain available. Examples include 2′-O-methyl
bases, [m⁶A–U](https://pmc.ncbi.nlm.nih.gov/articles/PMC4405242/), m⁵C–G,
Ψ–A and Ψ–G. Sugar methylation alone leaves the partner list unchanged.
The same policy applies in both alphabets. MODOMICS supplies the identities
and symbols. MXfold2 assigns the partner lists.

| Modification | Standard partners | Basis for the rule |
| --- | --- | --- |
| I, Im | C, U | Deamination of A gives a G-like face. [I–C and I–U](https://rnajournal.cshlp.org/content/30/5/512.full) fit GC and GU geometry. I–A is a purine–purine pair. |
| m¹A, m¹Am, m¹G, m¹Gm, m¹I, m¹Im | None | N1 methylation interferes with the pairing edge. [Duplex experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5016226/) support this for m¹A and m¹G. [Hoogsteen contacts](https://doi.org/10.1093/nar/gkv606) are outside the model. |
| m³C, N3-substituted U and Ψ, N⁶,N⁶-dimethyl-A, N⁴,N⁴-dimethyl-C | None | Substitution blocks a required donor or acceptor or places a bulky group on the pairing edge. |
| N²,N²-dimethyl-G and its derivatives | U | The two methyl groups interfere with GC. [GU wobble does not require the N² donor](https://doi.org/10.3389/frnar.2024.1460913). |
| t⁶A and related carbamoyladenosines | None | [t⁶A can suppress U–A pairing](https://doi.org/10.3390/ijms232113600). Intramolecular hydrogen bonding involves N1. |
| Wyosine family | None | [Ring formation from m¹G](https://pubmed.ncbi.nlm.nih.gov/17727881/) changes the guanine pairing face. |
| Lysidine and agmatidine | None | [Single-hydrogen-bond recognition of A at codon position 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11537720/) is specific evidence for decoding. We exclude these contacts from ordinary stems. |
| 2-thio- and 2-selenouridines with a free N3 | A, G | [Duplex measurements](https://doi.org/10.1038/s41598-025-34018-y) show changes in relative stability. [C5 substituents](https://pubmed.ncbi.nlm.nih.gov/40264317/) can favour G recognition. We keep wobble eligible. |
| S-geranylated 2-thiouridines | G | Geranylation changes the [role of N3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5159532/). [Duplex experiments and modelling](https://academic.oup.com/nar/article/44/13/6036/2457638) support a GC-like interaction with G and impaired pairing with A. |

These are modelling choices. The rules for related derivatives extrapolate
from a shared pairing face, with limited direct evidence for individual
compounds. Dihydrouridine and 5-methyldihydrouridine retain the conservative
exclusion used by MXfold2. [Nonplanarity](https://doi.org/10.1093/nar/gkv606)
and [duplex destabilization](https://pmc.ncbi.nlm.nih.gov/articles/PMC1924902/)
leave uncertainty about their treatment in stems. An empty list does not
establish that no physical interaction can occur.

Inosine keeps A as its biochemical parent for sequence conversion, scoring
and the two-modification intersection. Thus I–C is eligible and I–Cm is
excluded because Cm only accepts G. The mask and energy model are separate.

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
| Ψ–G | U–G | UG |

The mean applies to energy contributions. When a term depends on two
ambiguous pairs, all four combinations have weight ¼. Traceback distributes
the parameter counts with the same weights. The neural score is unchanged
by this averaging. This is an approximation for missing Turner parameters.
It does not determine which pairs are eligible.

To run the [regression tests](../tests/test_modified_pairing.py) after
rebuilding the native extension, use
`python -m unittest discover -s tests -p test_modified_pairing.py`.
