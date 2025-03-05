function Sobj = apply_khatri_sketch(S1, S2, obj)
% create a Gaussian sketching of size s x n^2
    SU = S1*obj.U;  
    SV = S2*obj.V;
    Sobj = diag(SU*SV');
end

