function Sobj = apply_khatri_sketch(S1, S2, obj)
% create a Gaussian sketching of size s x n^2
    if isa(obj, 'lr')
        SU = S1*obj.U;  
        SV = S2*obj.V;
        Sobj = diag(SU*SV');
    else
        m = size(S1, 2); n = size(S2, 2); k = size(obj, 2);
        mobj = reshape(obj, m, n, k);
        Sobj = zeros(size(S1, 1), k);
        for j = 1 : size(Sobj, 1)
            for k = 1 : size(Sobj, 3)
                Sobj(j, k) = S2(j, :) * mobj(:,:,k) * S1(j, :)';
            end
        end
    end
end

