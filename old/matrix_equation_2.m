%
% Find the minimum norm solution to \Delta u + f = 0, with free boundary.
%
% Matrix equation AXB' + CXD' = EF'

n = 128;
h = 1 / (n + 1);
A = spdiags(ones(n, 1) * [1 -2 1], 0:2, n, n+2);
B = spdiags(ones(n, 1), 1, n, n+2);
C = B';
D = A';

t = linspace(0, 1, n+2);
E = -exp(-(t - .5).^2);
F = exp(-(t - .5).^2);