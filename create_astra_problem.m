function [A, b, xex, release_memory] = create_astra_problem(n, nl, na, cuda)
%CREATE_ASTRA_PROBLEM 
%
%  nl = nlines
%  na = nangles
%  n = size of the image
%
%   xex is n x n, b is na x nl
%

vol_geom = astra_create_vol_geom(n, n);
proj_geom = astra_create_proj_geom('parallel', 1.0, nl, linspace2(0,pi,na));

% For CPU-based algorithms, a "projector" object specifies the projection
% model used. In this case, we use the "strip" model.
proj_id = astra_create_projector('strip', proj_geom, vol_geom);

% Create a sinogram from a phantom
P = phantom(n);

A = @(x, tflag) wrapper_astra_matvec(x, tflag, cuda, ...
    proj_geom, vol_geom, proj_id, n, nl, na);
xex = P(:);
b = A(xex, 'notransp');
release_memory = @() wrapper_astra_memory(proj_id);

end

function y = wrapper_astra_matvec(x, tflag, cuda, proj_geom, vol_geom, proj_id, n, nl, na)
    if strcmp(tflag, 'notransp')
        P = reshape(x, n, n);

        if cuda
            [sinogram_id, sinogram] = astra_create_sino_cuda(P, proj_geom, vol_geom);
        else
            [sinogram_id, sinogram] = astra_create_sino(P, proj_id);
        end
        astra_mex_data2d('delete', sinogram_id);

        y = sinogram(:);
    else
        sinogram = reshape(x, na, nl);

        if cuda
            vol = astra_create_backprojection_cuda(sinogram, proj_geom, vol_geom);
        else
            [vol_id, vol] = astra_create_backprojection(sinogram, proj_id);
            astra_mex_data2d('delete', vol_id);
        end

        y = vol(:);
    end
end

function wrapper_astra_memory(proj_id)
    astra_mex_projector('delete', proj_id);
end

