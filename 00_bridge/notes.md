# Bridge checkpoint notes (closed book first, then verify)

## B. Shapes through one attention block
B, T, C=768, nh=12, hs=64

## C. 124M param count by hand
Per component:

Formula (V, T, C, L):

Total:

Verified with `sum(p.numel() for p in model.parameters())`:
