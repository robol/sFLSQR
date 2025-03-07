classdef lr
    %LR Summary of this class goes here
    %   Detailed explanation goes here
    
    properties
        U
        V
    end
    
    methods
        function obj = lr(U, V)
            %LR 
            obj.U = U;
            obj.V = V;
            if size(obj.U, 1) < size(obj.U, 2) | size(obj.V, 1)< size(obj.V, 2)
                if size(obj.U, 1) < size(obj.V, 1)
                    obj.U = eye(size(U, 1));
                    obj.V = V*U';
                else
                    obj.U = U*V';
                    obj.V = eye(size(V, 1));
                end
            end
        end
    end
end

