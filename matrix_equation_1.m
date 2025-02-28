%
% Problem from Piccinini, Simoncini, ....
% 
%  AXB' + CXD' = EF'

n = 2001;
m = 1000; % Could be more, they use also 1200, ..., 1800
A = toeplitz([3,-1,-1/2,zeros(1,n-3)],[3,1,zeros(1,m-2)]);
C = toeplitz([-1, 3, zeros(1, n - 2)], [-1, 1/2, -1, zeros(1, m - 3)]);
% C = toeplitz([-1, 3, zeros(1, n - 2)], [-1, 2, -1, zeros(1, m - 3)]);
D = C;
B = A;

E = ones(n,1); F=ones(n,1);