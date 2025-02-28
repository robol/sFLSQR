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
        end
    end
end

