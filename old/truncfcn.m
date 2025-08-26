function vout = truncfcn(vin, n, truncind)

if isscalar(n)
    n1 = n; n2 = n;
else
    n1 = n(1); n2 = n(2);
end
vin = reshape(vin, n1, n2);
[Uv, Sv, Vv] = svd(vin);
Uv = Uv(:,1:truncind);
Sv = Sv(1:truncind,1:truncind);
Vv = Vv(:,1:truncind);
vout = Uv*Sv*Vv';
vout = vout(:);
